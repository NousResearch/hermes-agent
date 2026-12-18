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

    def test_auth_json_provider_scoped_fingerprint_ignores_unrelated_writes(self, tmp_path, monkeypatch):
        """Unrelated auth.json writes and volatile pool metadata must not bust another provider's catalog."""
        from hermes_cli import models as mod

        auth_path = tmp_path / "auth.json"
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))

        def write_auth(copilot_token, *, copilot_status=None, request_count=0, other_token="xai-1", updated_at=1):
            auth_path.write_text(json.dumps({
                "version": 1,
                "updated_at": updated_at,
                "credential_pool": {
                    "copilot": [{
                        "id": "device-1",
                        "source": "manual:device_code",
                        "access_token": copilot_token,
                        "last_status": copilot_status,
                        "request_count": request_count,
                    }],
                    "xai-oauth": [{
                        "id": "xai-1",
                        "source": "device_code",
                        "access_token": other_token,
                    }],
                },
            }), encoding="utf-8")

        live_models = ["gpt-6.3-astra", "claude-opus-5.5"]
        write_auth("ghu_account_a", updated_at=1)
        fp = mod._credential_fingerprint("copilot")
        mod._store_cache_entry("copilot", mod._cache_entry(fp, live_models))

        # Another provider rotating credentials + top-level updated_at + volatile pool status
        # on copilot's own row must keep the cached live catalog valid.
        write_auth("ghu_account_a", copilot_status="ok", request_count=7, other_token="xai-2", updated_at=2)
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids("copilot", non_blocking=True) == live_models
        spawn.assert_not_called()

        # Unrelated external CLI credential file rewrites must not bust copilot, while anthropic
        # still invalidates when Claude's credentials change.
        claude_creds = tmp_path / ".claude" / ".credentials.json"
        claude_creds.parent.mkdir(parents=True, exist_ok=True)
        claude_creds.write_text('{"accessToken": "a"}', encoding="utf-8")
        anthropic_before = mod._credential_fingerprint("anthropic")
        copilot_before = mod._credential_fingerprint("copilot")
        claude_creds.write_text('{"accessToken": "b"}', encoding="utf-8")
        assert mod._credential_fingerprint("copilot") == copilot_before
        assert mod._credential_fingerprint("anthropic") != anthropic_before

        # Changing copilot's own credential must still invalidate the cached catalog.
        write_auth("ghu_account_b", updated_at=3)
        with patch.object(mod, "_spawn_swr_refresh") as spawn:
            assert mod.cached_provider_model_ids("copilot", non_blocking=True) == []
        spawn.assert_called_once_with("copilot")

    @pytest.mark.parametrize("fallback,age,expected", [(False, 0, True), (True, 0, False), (False, 2, False)])
    def test_codex_gpt62_cache_requires_fresh_verified_discovery(self, monkeypatch, fallback, age, expected):
        from hermes_cli import models as mod

        gated = ["gpt-6.2-sol", "openai/gpt-6.2-astra"]
        row = {**self._cache_entry([*gated, "gpt-6-sol"], age), "fallback": fallback}
        monkeypatch.setattr(mod, "_load_provider_models_cache", lambda: {"openai-codex": row})
        monkeypatch.setattr(mod, "_credential_fingerprint", lambda _: "fp")
        monkeypatch.setattr(mod, "_spawn_swr_refresh", lambda _: None)
        monkeypatch.setattr(mod, "provider_model_ids", lambda *a, **kw: [])
        assert mod.cached_provider_model_ids("openai-codex", ttl_seconds=1, non_blocking=True) == (
            row["models"] if expected else ["gpt-6-sol"])
        assert mod.cached_provider_model_ids("openai-codex", force_refresh=True) == ["gpt-6-sol"]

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
