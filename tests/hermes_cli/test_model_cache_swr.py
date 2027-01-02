"""Stale-while-revalidate behavior for the model-id disk cache and the
remote model-catalog manifest.

Regression tests for the /model picker stall: when the 1h provider-models
cache TTL (or the catalog manifest TTL) lapsed mid-session, the picker
blocked on 8-9 serial /v1/models round-trips (~2-3s) before rendering.
With SWR, an expired-but-credential-matching entry is served immediately
and refreshed off-thread for the next open.
"""

from __future__ import annotations

import base64
import json
import os
import time
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def _reset_swr_state():
    import hermes_cli.models as models_mod
    with models_mod._swr_refresh_lock:
        models_mod._swr_refresh_inflight.clear()
    yield
    with models_mod._swr_refresh_lock:
        models_mod._swr_refresh_inflight.clear()


class TestProviderModelsSWR:
    def _cache_entry(self, models, age_seconds, fp="fp"):
        return {"fp": fp, "at": time.time() - age_seconds, "models": list(models)}

    def test_fresh_entry_served_without_refresh(self):
        import hermes_cli.models as mod

        cache = {"openrouter": self._cache_entry(["m1"], age_seconds=10)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids") as live:
            out = mod.cached_provider_model_ids("openrouter")
        assert out == ["m1"]
        spawn.assert_not_called()
        live.assert_not_called()

    def test_stale_entry_served_immediately_with_background_refresh(self):
        import hermes_cli.models as mod

        # 2h old — beyond the 1h TTL, within the 7d stale-serve window.
        cache = {"openrouter": self._cache_entry(["m1", "m2"], age_seconds=7200)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids") as live:
            out = mod.cached_provider_model_ids("openrouter")
        assert out == ["m1", "m2"]  # served stale, no blocking
        spawn.assert_called_once_with("openrouter")
        live.assert_not_called()  # the caller thread never hit the network

    def test_too_old_entry_blocks_on_live_fetch(self):
        import hermes_cli.models as mod

        age = mod._PROVIDER_MODELS_STALE_SERVE_MAX + 60
        cache = {"openrouter": self._cache_entry(["ancient"], age_seconds=age)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids", return_value=["fresh"]) as live:
            out = mod.cached_provider_model_ids("openrouter")
        assert out == ["fresh"]
        spawn.assert_not_called()
        live.assert_called_once()

    def test_credential_rotation_still_busts_stale_entry(self):
        import hermes_cli.models as mod

        # Stale entry with a DIFFERENT fingerprint (key rotated) must NOT be
        # served — it reflects the old credentials' catalog.
        cache = {"openrouter": self._cache_entry(["old-key-models"], 7200, fp="old")}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="new"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids", return_value=["new-key-models"]):
            out = mod.cached_provider_model_ids("openrouter")
        assert out == ["new-key-models"]
        spawn.assert_not_called()

    def test_codex_token_rotation_keeps_account_gated_models_for_same_principal(
        self, tmp_path, monkeypatch,
    ):
        import hermes_cli.models as mod

        def jwt(account_id, subject, nonce, exp=None):
            def segment(value):
                raw = json.dumps(value, separators=(",", ":")).encode()
                return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

            claims = {
                "sub": subject,
                "nonce": nonce,
                "https://api.openai.com/auth": {"chatgpt_account_id": account_id},
                **({"exp": exp} if exp is not None else {}),
            }
            return f"{segment({'alg': 'none'})}.{segment(claims)}.sig"

        auth_path = tmp_path / "auth.json"
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HOME", str(tmp_path))

        def write_auth(token, request_count, mtime_ns):
            auth_path.write_text(json.dumps({
                "version": 1,
                "credential_pool": {
                    "openai-codex": [{
                        "id": "primary",
                        "access_token": token,
                        "refresh_token": "refresh",
                        "request_count": request_count,
                    }],
                },
            }), encoding="utf-8")
            os.utime(auth_path, ns=(mtime_ns, mtime_ns))

        def seed(models):
            fp = mod._credential_fingerprint("openai-codex")
            mod._store_cache_entry("openai-codex", mod._cache_entry(fp, models))

        write_auth(jwt("account-a", "user-a", "first"), 0, 1_000_000_000)
        astra_models = ["gpt-6-astra", "gpt-6-astra-900k"]
        seed(astra_models)

        # Routine OAuth rotation and pool counters rewrite auth.json, but the
        # account-scoped catalog is still authoritative for the same principal.
        write_auth(jwt("account-a", "user-a", "rotated"), 12, 2_000_000_000)
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids("openai-codex", non_blocking=True) == astra_models
        spawn.assert_not_called()

        # Either principal component changing means a different entitlement boundary.
        write_auth(jwt("account-a", "user-b", "new-member"), 0, 3_000_000_000)
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids("openai-codex", non_blocking=True) == []
        spawn.assert_called_once_with("openai-codex")

        seed(astra_models)
        write_auth(jwt("account-b", "user-b", "new-account"), 0, 4_000_000_000)
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids("openai-codex", non_blocking=True) == []
        spawn.assert_called_once_with("openai-codex")

        # An expired token only ever yields the static fallback (no Astra); the refresh to a live
        # token for the same principal must bust that row instead of serving it for the whole TTL.
        write_auth(jwt("account-b", "user-b", "stale", exp=time.time() - 60), 0, 5_000_000_000)
        seed(["gpt-5.6-sol"])
        write_auth(jwt("account-b", "user-b", "fresh", exp=time.time() + 3600), 0, 6_000_000_000)
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids("openai-codex", non_blocking=True) == []
        spawn.assert_called_once_with("openai-codex")

    @pytest.mark.parametrize("provider", ["openai", "openai-api"])
    @pytest.mark.parametrize("fallback,age,expected", [
        (False, 0, True),
        (True, 0, False),
        (False, 2, True),  # Same-credential discovery stays valid during SWR.
        (False, 8 * 24 * 3600, False),
    ])
    def test_openai_astra63_cache_requires_verified_discovery(self, monkeypatch, provider, fallback, age, expected):
        from hermes_cli import models as mod

        monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model = "gpt-6.3-astra"
        default = mod.static_catalog(provider)[0]
        row = {**self._cache_entry([model, default], age), "fallback": fallback}
        monkeypatch.setattr(mod, "_load_provider_models_cache", lambda: {provider: row})
        monkeypatch.setattr(mod, "_credential_fingerprint", lambda _: "fp")
        monkeypatch.setattr(mod, "_spawn_swr_refresh", lambda _: None)
        result = mod.cached_provider_model_ids(provider, non_blocking=True, ttl_seconds=1)
        assert (model in result) is expected
        assert default in result

        # A failed official refresh must not resurrect a previously seen model.
        # OpenAI-compatible endpoints retain their existing cache behavior.
        monkeypatch.setattr(mod, "provider_model_ids", lambda *a, **kw: [])
        assert mod.cached_provider_model_ids(provider, force_refresh=True) == [default]
        monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.corp.test/v1")
        assert mod.cached_provider_model_ids(provider, force_refresh=True) == [model, default]

    @pytest.mark.parametrize("provider", ["openai", "openai-api"])
    def test_openai_astra63_key_change_invalidates_discovered_model(self, monkeypatch, provider):
        from hermes_cli import models as mod

        monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-a")
        model = "gpt-6.3-astra"
        default = mod.static_catalog(provider)[0]
        with patch.object(mod, "fetch_api_models", return_value=[default, model]):
            assert mod.cached_provider_model_ids(provider, force_refresh=True) == [default, model]
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-b")
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids(provider, non_blocking=True) == []
        spawn.assert_called_once_with(provider)
        with patch.object(mod, "fetch_api_models", return_value=[default]):
            assert mod.cached_provider_model_ids(provider, force_refresh=True) == [default]

    @pytest.mark.parametrize("fallback,age,expected", [(False, 0, True), (True, 0, False), (False, 2, True)])
    def test_codex_gpt62_cache_requires_verified_discovery(self, monkeypatch, fallback, age, expected):
        """A real same-credential catalog proves entitlement for its whole SWR window; only a
        curated fallback (no discovery) hides gated models. The stale row is still served while a
        background refresh revalidates it."""
        from hermes_cli import models as mod

        gated = ["gpt-6.2-sol", "openai/gpt-6.2-astra"]
        row = {**self._cache_entry([*gated, "gpt-6-sol"], age), "fallback": fallback}
        monkeypatch.setattr(mod, "_load_provider_models_cache", lambda: {"openai-codex": row})
        monkeypatch.setattr(mod, "_credential_fingerprint", lambda _: "fp")
        monkeypatch.setattr(mod, "_spawn_swr_refresh", lambda _: None)
        monkeypatch.setattr(mod, "provider_model_ids", lambda *a, **kw: [])
        assert mod.cached_provider_model_ids("openai-codex", ttl_seconds=1, non_blocking=True) == (
            row["models"] if expected else ["gpt-6-sol"])
        # A live fetch that degrades to the curated list must not restore gated rows either.
        assert mod.cached_provider_model_ids("openai-codex", force_refresh=True) == ["gpt-6-sol"]

    def test_stale_codex_catalog_keeps_account_models_while_refreshing(self):
        """Regression: a real 1h+ catalog for this exact principal must keep its discovered
        models (gpt-6.3-astra / gpt-6.2-sol / ...) on the stale-serve path instead of collapsing
        to the hardcoded list until the next refresh lands."""
        import hermes_cli.models as mod

        models = ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra", "gpt-6-sol"]
        cache = {"openai-codex": self._cache_entry(models, age_seconds=7200)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids") as live:
            out = mod.cached_provider_model_ids("openai-codex")
        assert out == models
        spawn.assert_called_once_with("openai-codex")
        live.assert_not_called()

    @pytest.mark.parametrize("fp,fallback,expected", [
        ("fp", True, ["gpt-6-sol"]),   # curated placeholder: never proves account entitlement
        ("other", False, []),          # another principal's catalog: not this picker's models
    ])
    def test_unverified_codex_catalog_still_hides_account_models(self, fp, fallback, expected):
        import hermes_cli.models as mod

        gated = ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-sol"]
        row = {**self._cache_entry(gated, age_seconds=7200, fp=fp), "fallback": fallback}
        with patch.object(mod, "_load_provider_models_cache", return_value={"openai-codex": row}), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids", return_value=[]):
            out = mod.cached_provider_model_ids("openai-codex")
        assert out == expected
        spawn.assert_not_called()

    def test_force_refresh_bypasses_swr(self):
        import hermes_cli.models as mod

        cache = {"openrouter": self._cache_entry(["m1"], age_seconds=7200)}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "_spawn_swr_refresh") as spawn, \
             patch.object(mod, "provider_model_ids", return_value=["live"]) as live:
            out = mod.cached_provider_model_ids("openrouter", force_refresh=True)
        assert out == ["live"]
        spawn.assert_not_called()
        live.assert_called_once_with("openrouter", force_refresh=True)

    def test_swr_refresh_dedupes_inflight(self):
        import hermes_cli.models as mod

        started = []

        class FakeThread:
            def __init__(self, target=None, daemon=None, name=None):
                started.append(name)
                self._target = target

            def start(self):
                pass  # never run — keeps the provider marked in-flight

        with patch.object(mod.threading, "Thread", FakeThread):
            mod._spawn_swr_refresh("openrouter")
            mod._spawn_swr_refresh("openrouter")  # deduped
            mod._spawn_swr_refresh("nous")
        assert started == ["model-cache-swr-openrouter", "model-cache-swr-nous"]

    def test_swr_refresh_writes_cache_and_clears_inflight(self):
        import hermes_cli.models as mod

        saved = {}

        def fake_save(data):
            saved.update(data)

        captured = {}

        class InlineThread:
            def __init__(self, target=None, daemon=None, name=None):
                captured["target"] = target

            def start(self):
                captured["target"]()  # run synchronously

        with patch.object(mod.threading, "Thread", InlineThread), \
             patch.object(mod, "provider_model_ids", return_value=["fresh1", "fresh2"]), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_load_provider_models_cache", return_value={}), \
             patch.object(mod, "_save_provider_models_cache", side_effect=fake_save):
            mod._spawn_swr_refresh("openrouter")

        assert saved["openrouter"]["models"] == ["fresh1", "fresh2"]
        assert "openrouter" not in mod._swr_refresh_inflight  # cleared on completion


class TestCatalogSWR:
    def test_stale_disk_catalog_served_with_background_refresh(self, tmp_path, monkeypatch):
        import hermes_cli.model_catalog as mc

        manifest = {"version": 1, "providers": {"nous": {"models": [{"id": "hermes-4"}]}}}
        monkeypatch.setattr(mc, "_catalog_cache", None)
        monkeypatch.setattr(mc, "_catalog_cache_source_mtime", 0.0)
        with patch.object(mc, "_load_catalog_config", return_value={
                 "enabled": True, "ttl_hours": 1.0, "url": "https://example/cat.json",
                 "providers": {}}), \
             patch.object(mc, "_read_disk_cache", return_value=mc._DiskCopy(manifest, time.time() - 7200, None)), \
             patch.object(mc, "_spawn_catalog_swr_refresh") as spawn, \
             patch.object(mc, "_fetch_manifest_with_fallback") as fetch:
            out = mc.get_catalog()
        assert out == manifest  # stale copy served without blocking
        spawn.assert_called_once()
        fetch.assert_not_called()

    def test_cold_cache_still_blocks_on_fetch(self, monkeypatch):
        import hermes_cli.model_catalog as mc

        manifest = {"version": 1, "providers": {}}
        monkeypatch.setattr(mc, "_catalog_cache", None)
        monkeypatch.setattr(mc, "_catalog_cache_source_mtime", 0.0)
        with patch.object(mc, "_load_catalog_config", return_value={
                 "enabled": True, "ttl_hours": 1.0, "url": "https://example/cat.json",
                 "providers": {}}), \
             patch.object(mc, "_read_disk_cache", return_value=None), \
             patch.object(mc, "_spawn_catalog_swr_refresh") as spawn, \
             patch.object(mc, "_write_disk_cache"), \
             patch.object(mc, "_fetch_manifest_with_fallback",
                          return_value=mc.Changed(body=manifest, etag="", url="https://example/cat.json")) as fetch:
            out = mc.get_catalog()
        assert out == manifest
        fetch.assert_called_once()
        spawn.assert_not_called()


class TestCorruptCacheRowDegradation:
    """A corrupted 'at' in the user-editable provider_models_cache.json must
    degrade cached_provider_model_ids to a cache miss (live fetch), never
    raise through the picker (which has no try/except at its call sites)."""

    @pytest.mark.parametrize("bad_at", ["yesterday", None, True])
    def test_corrupt_at_falls_back_to_live_fetch(self, bad_at):
        import hermes_cli.models as mod

        cache = {"openrouter": {"fp": "fp", "at": bad_at, "models": ["corrupt-row"]}}
        with patch.object(mod, "_load_provider_models_cache", return_value=cache), \
             patch.object(mod, "_credential_fingerprint", return_value="fp"), \
             patch.object(mod, "_save_provider_models_cache"), \
             patch.object(mod, "provider_model_ids", return_value=["live-model"]) as live:
            out = mod.cached_provider_model_ids("openrouter")
        assert out == ["live-model"]
        live.assert_called_once()


class TestApiKeyEnvFingerprintIgnoresHomeAuthJson:
    """Env-keyed API providers (Cursor, OpenRouter, …) must not digest home-wide
    auth.json: an unrelated OAuth refresh would miss the disk cache and the GUI
    non-blocking picker would show curated seed models only.

    Uses OpenRouter (built-in api_key identity) so the assertion does not depend on
    a Cursor plugin being installed into a throwaway HERMES_HOME.
    """

    def test_openrouter_fingerprint_stable_across_auth_json_rewrite(self, tmp_path, monkeypatch):
        import hermes_cli.models as mod

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
        assert mod._api_key_env_catalog_identity("openrouter") is True
        auth = tmp_path / "auth.json"
        auth.write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {}}), encoding="utf-8")
        os.utime(auth, ns=(1_000_000_000, 1_000_000_000))

        before = mod._credential_fingerprint("openrouter")
        auth.write_text(json.dumps({
            "version": 1,
            "providers": {},
            "credential_pool": {"openai-codex": [{"id": "x", "access_token": "rotated"}]},
        }), encoding="utf-8")
        os.utime(auth, ns=(2_000_000_000, 2_000_000_000))
        after = mod._credential_fingerprint("openrouter")
        assert before == after

        monkeypatch.setenv("OPENROUTER_API_KEY", "other-openrouter-key")
        assert mod._credential_fingerprint("openrouter") != before

    def test_openrouter_non_blocking_keeps_catalog_when_auth_json_rewrites(
        self, tmp_path, monkeypatch,
    ):
        import hermes_cli.models as mod

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
        auth = tmp_path / "auth.json"
        auth.write_text("{}", encoding="utf-8")
        os.utime(auth, ns=(1_000_000_000, 1_000_000_000))

        catalog = ["openrouter/auto", "anthropic/claude-sonnet-4.5"]
        fp = mod._credential_fingerprint("openrouter")
        mod._store_cache_entry("openrouter", mod._cache_entry(fp, catalog))

        auth.write_text(json.dumps({"credential_pool": {"x": []}}), encoding="utf-8")
        os.utime(auth, ns=(9_000_000_000, 9_000_000_000))
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            out = mod.cached_provider_model_ids("openrouter", non_blocking=True)
        assert out == catalog
        spawn.assert_not_called()
