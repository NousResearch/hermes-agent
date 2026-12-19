"""Cache-contract tests for ``cached_fetch_api_models()``.

Custom OpenAI-compatible endpoints (named ``custom_providers`` rows, bare
``provider: custom``, and per-endpoint-map entries) previously called
``fetch_api_models()`` directly with no disk cache, so the current custom
endpoint's ``/v1/models`` got a live HTTP round-trip on literally every
``/model`` open (#72762). ``cached_fetch_api_models()`` gives custom
endpoints the same ``provider_models_cache.json`` TTL cache first-class
providers already get via ``cached_provider_model_ids()``.

These pin the cache contract directly (hit / stale / rotation / refresh /
fallback), separate from ``test_model_switch_custom_providers.py``'s
higher-level picker-shape tests.
"""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest

from tests.waiting import wait_until


class TestCachedFetchApiModels:
    def _entry(self, models, age_seconds, fp="fp"):
        return {"fp": fp, "at": time.time() - age_seconds, "models": list(models)}

    def test_fresh_entry_served_without_live_fetch(self):
        import hermes_cli.models as mod

        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["m1", "m2"], age_seconds=10)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache") as save, \
             patch.object(mod, "fetch_api_models") as live:
            out = mod.cached_fetch_api_models("sk-key", "https://gw.example.com/v1")
        assert out == ["m1", "m2"]
        live.assert_not_called()
        save.assert_not_called()

    def test_cache_key_normalizes_trailing_slash_and_case(self):
        """A saved entry for the lowercased/rstripped URL must be hit even
        when the caller passes a differently-cased URL with a trailing
        slash — config.yaml entries are not guaranteed to be normalized."""
        import hermes_cli.models as mod

        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["m1"], age_seconds=10)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "fetch_api_models") as live:
            out = mod.cached_fetch_api_models("sk-key", "HTTPS://GW.example.com/v1/")
        assert out == ["m1"]
        live.assert_not_called()

    def test_expired_entry_triggers_live_fetch_and_is_persisted(self):
        import hermes_cli.models as mod

        # Beyond the stale-serve window, so the wrapper must block on a
        # live fetch (within the window it stale-serves + refreshes off
        # thread — covered in TestSalvageFollowups).
        too_old = mod._PROVIDER_MODELS_STALE_SERVE_MAX + 60
        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["old"], age_seconds=too_old)}
        saved = {}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache", side_effect=saved.update), \
             patch.object(mod, "fetch_api_models", return_value=["fresh-a", "fresh-b"]) as live:
            out = mod.cached_fetch_api_models(
                "sk-key", "https://gw.example.com/v1", ttl_seconds=3600
            )
        assert out == ["fresh-a", "fresh-b"]
        live.assert_called_once()
        assert saved["custom:https://gw.example.com/v1#fp"]["models"] == ["fresh-a", "fresh-b"]
        assert saved["custom:https://gw.example.com/v1#fp"]["fp"] == "fp"

    def test_rotated_api_key_busts_cache_even_when_fresh(self):
        """A same-age entry with a DIFFERENT fingerprint (key rotated, or
        extra_headers edited) must not be served — it reflects the old
        credentials' catalog."""
        import hermes_cli.models as mod

        cache = {"custom:https://gw.example.com/v1#old-fp": self._entry(["old-key-models"], 10, fp="old-fp")}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="new-fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "fetch_api_models", return_value=["new-key-models"]) as live:
            out = mod.cached_fetch_api_models("sk-new-key", "https://gw.example.com/v1")
        assert out == ["new-key-models"]
        live.assert_called_once()

    def test_force_refresh_bypasses_fresh_cache(self):
        import hermes_cli.models as mod

        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["stale-but-fresh"], age_seconds=5)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "fetch_api_models", return_value=["forced-live"]) as live:
            out = mod.cached_fetch_api_models(
                "sk-key", "https://gw.example.com/v1", force_refresh=True
            )
        assert out == ["forced-live"]
        live.assert_called_once()

    def test_live_failure_falls_back_to_stale_same_fingerprint_entry(self):
        """Stale data beats no data when the endpoint is flaky (#72762
        proposed-fix: 'same stale-beats-nothing fallback as
        cached_provider_model_ids')."""
        import hermes_cli.models as mod

        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["last-known-good"], age_seconds=99999, fp="fp")}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache") as save, \
             patch.object(mod, "fetch_api_models", return_value=None):
            out = mod.cached_fetch_api_models("sk-key", "https://gw.example.com/v1")
        assert out == ["last-known-good"]
        save.assert_not_called()  # nothing new to persist

    def test_live_failure_with_no_matching_entry_returns_live_value(self):
        import hermes_cli.models as mod

        with patch.object(mod, "_load_provider_models_cache", return_value={}), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache") as save, \
             patch.object(mod, "fetch_api_models", return_value=None):
            out = mod.cached_fetch_api_models("sk-key", "https://gw.example.com/v1")
        assert out is None
        save.assert_not_called()


class TestCacheOnly:
    """``cache_only=True`` is the non-blocking read used by picker opens that
    deliberately skip live probing. The caller's thread never fetches; a
    past-TTL entry is served AND revalidated off-thread so a newly loaded local
    model appears on a later open instead of hiding for the whole stale window."""

    def _entry(self, models, age_seconds, fp="fp"):
        return {"fp": fp, "at": time.time() - age_seconds, "models": list(models)}

    def _call(self, cache, *, fp="fp", expect_revalidate=False, **kwargs):
        import hermes_cli.models as mod

        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value=fp), \
             patch.object(mod, "_save_provider_models_cache") as save, \
             patch.object(mod, "_spawn_swr_refresh") as swr, \
             patch.object(mod, "fetch_api_models") as live:
            out = mod.cached_fetch_api_models(
                "sk-key", "https://gw.example.com/v1", cache_only=True, **kwargs
            )
        live.assert_not_called()  # the caller's thread never blocks on the network
        save.assert_not_called()
        assert swr.called == expect_revalidate
        return out

    def test_fresh_entry_is_served(self):
        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["m1", "m2"], 10)}
        assert self._call(cache) == ["m1", "m2"]

    def test_entry_past_ttl_is_still_served_within_the_stale_window(self):
        """The TTL governs when to *revalidate*, and cache_only cannot. Inside
        the stale-serve bound the entry is still the best answer available —
        collapsing to the config subset an hour in would reintroduce the bug."""
        import hermes_cli.models as mod

        age = mod._PROVIDER_MODELS_CACHE_TTL + 60
        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["m1", "m2"], age)}
        assert self._call(cache, expect_revalidate=True) == ["m1", "m2"]

    def test_entry_beyond_the_stale_window_is_a_miss(self):
        import hermes_cli.models as mod

        age = mod._PROVIDER_MODELS_STALE_SERVE_MAX + 60
        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["ancient"], age)}
        assert self._call(cache) is None

    def test_empty_cache_is_a_miss(self):
        assert self._call({}) is None

    def test_rotated_credentials_are_a_miss(self):
        cache = {"custom:https://gw.example.com/v1#old-fp": self._entry(["old"], 10, fp="old-fp")}
        assert self._call(cache, fp="new-fp") is None

    def test_force_refresh_is_a_miss_rather_than_a_live_fetch(self):
        """cache_only outranks force_refresh: the caller has said no network,
        so an un-revalidatable entry is withheld instead of fetched."""
        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["m1"], 10)}
        assert self._call(cache, force_refresh=True) is None

    def test_missing_base_url_is_a_miss_rather_than_a_live_fetch(self):
        import hermes_cli.models as mod

        with patch.object(mod, "fetch_api_models") as live:
            out = mod.cached_fetch_api_models("sk-key", "", cache_only=True)
        assert out is None
        live.assert_not_called()

    def test_empty_live_result_is_not_persisted(self):
        """An empty list from a transient error must never pin an empty
        cache entry over real data on the next open."""
        import hermes_cli.models as mod

        with patch.object(mod, "_load_provider_models_cache", return_value={}), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache") as save, \
             patch.object(mod, "fetch_api_models", return_value=[]):
            out = mod.cached_fetch_api_models("sk-key", "https://gw.example.com/v1")
        assert out == []
        save.assert_not_called()

    def test_blank_base_url_skips_cache_entirely(self):
        """No base_url means nothing to key the cache on — call straight
        through to fetch_api_models rather than caching under an empty key."""
        import hermes_cli.models as mod

        with patch.object(mod, "_load_provider_models_cache") as load, \
             patch.object(mod, "fetch_api_models", return_value=["x"]) as live:
            out = mod.cached_fetch_api_models("sk-key", "")
        assert out == ["x"]
        live.assert_called_once()
        load.assert_not_called()

    def test_fingerprint_ignores_timeout_but_reacts_to_headers(self):
        """Sanity check on the real (non-mocked) fingerprint helper: it must
        not vary with call-only params like timeout, but must vary with the
        actual credential/header inputs."""
        import hermes_cli.models as mod

        fp_a = mod._custom_endpoint_fingerprint("sk-key", None, {"X-Tenant": "a"})
        fp_b = mod._custom_endpoint_fingerprint("sk-key", None, {"X-Tenant": "b"})
        fp_a_again = mod._custom_endpoint_fingerprint("sk-key", None, {"X-Tenant": "a"})
        assert fp_a != fp_b
        assert fp_a == fp_a_again


class TestCachedFetchApiModelsDiskRoundTrip:
    """End-to-end through the real (per-test-isolated) provider_models_cache.json
    disk file rather than mocked load/save, so a regression in the on-disk
    schema (e.g. a key collision with provider-slug entries) would show up
    here even if the mocked unit tests above stayed green."""

    def test_second_call_within_ttl_hits_disk_cache_no_live_fetch(self, monkeypatch):
        import hermes_cli.models as mod

        calls = []

        def fake_fetch(api_key, base_url, **kwargs):
            calls.append((api_key, base_url))
            return ["disk-cached-model"]

        monkeypatch.setattr(mod, "fetch_api_models", fake_fetch)

        first = mod.cached_fetch_api_models("sk-key", "https://gw.example.com/v1")
        second = mod.cached_fetch_api_models("sk-key", "https://gw.example.com/v1")

        assert first == ["disk-cached-model"]
        assert second == ["disk-cached-model"]
        assert len(calls) == 1, "second open must be served from disk, not a fresh live fetch"

    def test_custom_key_does_not_collide_with_provider_slug_cache(self, monkeypatch):
        """A custom endpoint literally named e.g. 'openrouter' in its
        base_url must not read/write the same cache slot as the first-class
        'openrouter' provider slug used by cached_provider_model_ids()."""
        import hermes_cli.models as mod

        monkeypatch.setattr(
            mod, "fetch_api_models", lambda *a, **k: ["custom-endpoint-model"]
        )
        monkeypatch.setattr(
            mod, "provider_model_ids", lambda *a, **k: ["openrouter-curated-model"]
        )

        mod.cached_fetch_api_models("sk-key", "https://openrouter.ai/v1")
        mod.cached_provider_model_ids("openrouter")

        cache = mod._load_provider_models_cache()
        custom_rows = [v for k, v in cache.items() if k.startswith("custom:https://openrouter.ai/v1#")]
        assert [row["models"] for row in custom_rows] == [["custom-endpoint-model"]]
        assert cache["openrouter"]["models"] == ["openrouter-curated-model"]

    def test_same_url_distinct_credentials_keep_separate_rows(self, tmp_path, monkeypatch):
        """N custom_providers rows sharing one proxy URL with different keys (#106184): a probe
        for key B must not evict key A's catalog, and a cache-only read for A must still hit."""
        import hermes_cli.models as mod

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setattr(mod, "fetch_api_models", lambda key, *a, **k: [f"models-for-{key}"])

        url = "https://proxy.example.com/v1"
        assert mod.cached_fetch_api_models("sk-A", url) == ["models-for-sk-A"]
        assert mod.cached_fetch_api_models("sk-B", url) == ["models-for-sk-B"]

        monkeypatch.setattr(mod, "fetch_api_models", lambda *a, **k: pytest.fail("cache miss"))
        assert mod.cached_fetch_api_models("sk-A", url, cache_only=True) == ["models-for-sk-A"]
        assert mod.cached_fetch_api_models("sk-B", url, cache_only=True) == ["models-for-sk-B"]


class TestSalvageFollowups:
    """Follow-up behaviors added while salvaging PR #80740: SWR stale-serve
    parity with cached_provider_model_ids, and corrupt-cache degradation."""

    def _entry(self, models, age_seconds, fp="fp"):
        return {"fp": fp, "at": time.time() - age_seconds, "models": list(models)}

    def test_expired_entry_within_stale_window_is_served_and_refreshed_off_thread(self):
        """TTL-expired (but < stale-serve max) entries must be served
        immediately — the picker never blocks on a live round-trip — while a
        background refresh is spawned for the next open."""
        import hermes_cli.models as mod

        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["stale-ok"], age_seconds=7200)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "fetch_api_models") as live:
            out = mod.cached_fetch_api_models(
                "sk-key", "https://gw.example.com/v1", ttl_seconds=3600
            )
        assert out == ["stale-ok"]
        live.assert_not_called()
        spawn.assert_called_once()
        assert spawn.call_args[0][0] == "custom:https://gw.example.com/v1#fp"

    def test_entry_beyond_stale_window_blocks_on_live_fetch(self):
        import hermes_cli.models as mod

        too_old = mod._PROVIDER_MODELS_STALE_SERVE_MAX + 60
        cache = {"custom:https://gw.example.com/v1#fp": self._entry(["ancient"], age_seconds=too_old)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "fetch_api_models", return_value=["fresh"]) as live:
            out = mod.cached_fetch_api_models("sk-key", "https://gw.example.com/v1")
        assert out == ["fresh"]
        live.assert_called_once()
        spawn.assert_not_called()

    def test_swr_refresh_fn_writes_custom_entry_through_shared_scaffolding(self):
        """The generalized _spawn_swr_refresh(key, refresh_fn) must persist a
        custom-endpoint entry via the shared inflight-dedupe machinery."""
        import threading as _threading

        import hermes_cli.models as mod

        done = _threading.Event()
        saved = {}

        def fake_save(data):
            saved.update(data)
            done.set()

        with patch.object(mod, "_load_provider_models_cache", return_value={}), \
             patch.object(mod, "_save_provider_models_cache", side_effect=fake_save):
            mod._spawn_swr_refresh(
                "custom:https://gw.example.com/v1#fp",
                lambda: {"fp": "fp", "at": time.time(), "models": ["refreshed"]},
            )
            assert done.wait(timeout=5), "background refresh did not complete"
        assert saved["custom:https://gw.example.com/v1#fp"]["models"] == ["refreshed"]
        # The save fires before the worker's finally drops the inflight key (and the cache lock
        # release sits between them): wait for the dedupe slot instead of racing the thread.
        wait_until(lambda: "custom:https://gw.example.com/v1#fp" not in mod._swr_refresh_inflight,
                   what="SWR inflight key released")

    def test_corrupt_at_field_degrades_to_live_fetch_instead_of_raising(self):
        """provider_models_cache.json is user-editable; a corrupted 'at' must
        be a cache miss (live fetch), never an exception out of the wrapper."""
        import hermes_cli.models as mod

        cache = {
            "custom:https://gw.example.com/v1#fp": {
                "fp": "fp", "at": "yesterday", "models": ["corrupt-row"],
            }
        }
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "fetch_api_models", return_value=["live-models"]) as live:
            out = mod.cached_fetch_api_models("sk-key", "https://gw.example.com/v1")
        assert out == ["live-models"]
        live.assert_called_once()


class TestProbeApiModelsNegativeCache:
    """#81123: a fully-failed /models probe must degrade fast, not re-burn
    connect timeouts per URL candidate on every picker open."""

    @pytest.fixture(autouse=True)
    def _clear_probe_neg_cache(self):
        import hermes_cli.models as mod

        mod._probe_neg_cache.clear()
        yield
        mod._probe_neg_cache.clear()

    def _fail(self, req, **kw):
        raise TimeoutError("connect timed out")

    def test_repeat_failure_within_ttl_skips_network(self, monkeypatch):
        import hermes_cli.models as mod

        monkeypatch.setattr(mod, "_urlopen_model_catalog_request", self._fail)
        r1 = mod.probe_api_models("", "https://blackhole.invalid/v1", timeout=1.0)
        calls = []
        monkeypatch.setattr(
            mod, "_urlopen_model_catalog_request",
            lambda req, **kw: calls.append(req.full_url) or self._fail(req, **kw),
        )
        r2 = mod.probe_api_models("", "https://blackhole.invalid/v1/", timeout=1.0)
        assert (r1["models"], r2["models"]) == (None, None)
        assert calls == []  # /v1 + root share one host:port entry
        assert r2["probed_url"] == "https://blackhole.invalid/v1/models"

    def test_http_error_from_a_reachable_host_is_not_cached_as_unreachable(self, monkeypatch):
        import urllib.error

        import hermes_cli.models as mod

        def _unauthorized(req, **kw):
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

        monkeypatch.setattr(mod, "_urlopen_model_catalog_request", _unauthorized)
        assert mod.probe_api_models("bad-key", "https://reachable.invalid/v1", timeout=1.0)["models"] is None
        # The host answered; a corrected key must probe again immediately.
        assert "reachable.invalid:443" not in mod._probe_neg_cache

    def test_expired_entry_reprobes_and_success_clears_it(self, monkeypatch):
        import hermes_cli.models as mod

        key = "blackhole.invalid:443"
        old = time.monotonic() - mod._PROBE_NEG_TTL - 1
        mod._probe_neg_cache[key] = old
        monkeypatch.setattr(mod, "_urlopen_model_catalog_request", self._fail)
        out = mod.probe_api_models("", "https://blackhole.invalid/v1", timeout=1.0)
        assert out["models"] is None
        assert mod._probe_neg_cache[key] > old  # expiry re-probed and re-recorded

        mod._probe_neg_cache[key] = old  # expired again: the real probe runs

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b'{"data": [{"id": "m1"}]}'

        monkeypatch.setattr(mod, "_urlopen_model_catalog_request", lambda req, **kw: _Resp())
        ok = mod.probe_api_models("", "https://blackhole.invalid/v1", timeout=1.0)
        assert ok["models"] == ["m1"]
        assert key not in mod._probe_neg_cache  # recovery is not masked by the stale entry


class TestConfigOwnedCatalogTTL:
    """A relay that owns the exposed model set (magpie, LiteLLM, in-house gateway) rewrites
    ``providers.<name>.models`` on its own schedule, so two knobs keep the picker honest:
    a configurable TTL and a fingerprint salted with the declared list."""

    def test_ttl_comes_from_model_catalog_config(self, monkeypatch):
        import hermes_cli.config as config_mod
        import hermes_cli.models as mod

        monkeypatch.setattr(
            config_mod, "load_config_readonly", lambda *a, **k: {"model_catalog": {"provider_models_ttl_minutes": 1}}
        )
        assert mod.provider_models_cache_ttl_seconds() == 60

    def test_ttl_is_clamped_and_bad_values_fall_back_to_one_hour(self, monkeypatch):
        import hermes_cli.config as config_mod
        import hermes_cli.models as mod

        for raw, expected in (
            (0, 3600), (True, 3600), ("nope", 3600), ("nan", 3600), ("inf", 3600),
            (0.5, 60), (999999, mod._PROVIDER_MODELS_STALE_SERVE_MAX),
        ):
            monkeypatch.setattr(
                config_mod, "load_config_readonly", lambda *a, **k: {"model_catalog": {"provider_models_ttl_minutes": raw}}
            )
            assert mod.provider_models_cache_ttl_seconds() == expected

    def test_short_ttl_turns_a_twelve_minute_entry_into_stale_serve(self, monkeypatch):
        import hermes_cli.config as config_mod
        import hermes_cli.models as mod

        monkeypatch.setattr(
            config_mod, "load_config_readonly", lambda *a, **k: {"model_catalog": {"provider_models_ttl_minutes": 1}}
        )
        cache = {
            "custom:https://gw.example.com/v1#fp": {
                "fp": "fp", "at": time.time() - 720, "models": ["m1"],
            }
        }
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_custom_endpoint_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "fetch_api_models") as live:
            out = mod.cached_fetch_api_models("sk-key", "https://gw.example.com/v1")
        assert out == ["m1"]
        live.assert_not_called()
        spawn.assert_called_once()

    def test_unexpected_model_catalog_type_keeps_default_ttl(self):
        import hermes_cli.models as mod

        assert mod.provider_models_cache_ttl_seconds({"model_catalog": "bad-config"}) == 3600

    def test_rewritten_declaration_never_serves_previous_catalog(self, monkeypatch, tmp_path):
        import hermes_cli.config as config_mod
        import hermes_cli.models as mod

        url = "https://gw.example.com/v1"
        provider = {"base_url": url}
        cfg = {"providers": {"relay": provider}}
        monkeypatch.setattr(config_mod, "load_config_readonly", lambda: cfg)
        monkeypatch.setattr(mod, "_provider_models_cache_path", lambda: tmp_path / "provider_models.json")
        with patch.object(mod, "fetch_api_models", side_effect=[["initial"], ["after-edit"], None, ["after-revert"]]) as live:
            assert mod.cached_fetch_api_models("sk-key", url) == ["initial"]
            provider["models"] = ["declared-a"]
            assert mod.cached_fetch_api_models("sk-key", url, cache_only=True) is None
            assert mod.cached_fetch_api_models("sk-key", url) == ["after-edit"]
            assert mod.cached_fetch_api_models("sk-key", url) == ["after-edit"]
            del provider["models"]
            # Even when the relay is offline, do not resurrect either old catalog.
            assert mod.cached_fetch_api_models("sk-key", url) is None
            assert mod.cached_fetch_api_models("sk-key", url) == ["after-revert"]
        assert live.call_count == 4

    def test_declared_marker_keys_do_not_define_a_model(self):
        import hermes_cli.models as mod

        assert mod._declared_model_ids({"m1": {}, "__explicit_model_allowlist__": True}) == ["m1"]
        assert mod._declared_model_ids([{"id": "m2"}, "__discovered_model_catalog__", "m3", None]) == ["m2", "m3"]

    def test_discovered_catalogs_are_not_salted_only_foreign_declarations_are(self):
        """Hermes's own persisted discovery must not salt: it would invalidate the cache row the
        probe just wrote on every save. A relay-written ``providers.<name>.models`` must."""
        import hermes_cli.models as mod

        cfg = {
            "providers": {"magpie": {"base_url": "https://gw.example.com/v1", "models": ["auto/a", "auto/b"]}},
            "custom_providers": [
                {
                    "name": "Local",
                    "base_url": "https://gw.example.com/v1/",
                    "models": {"m1": {}, "m2": {}},
                    "models_discovered": True,
                }
            ],
        }
        assert mod._declared_models_for_endpoint("https://gw.example.com/v1", cfg) == ["auto/a", "auto/b"]
