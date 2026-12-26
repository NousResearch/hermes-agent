"""Catalog-cache fingerprint stability and invalidation for ``auth.json`` credential pools.

Exercises the real ``CredentialPool`` write paths (``select``, 401 rotation, 429 cooldown,
per-model cooldown, and global-root fallback) against ``hermes_cli.models._credential_fingerprint``
and ``cached_provider_model_ids(..., non_blocking=True)``.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch


def _write_auth(path: Path, pool: dict, *, updated_at: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": 1, "updated_at": updated_at, "credential_pool": pool}),
        encoding="utf-8",
    )


def _seed_cache(provider: str, model_ids: list[str]) -> str:
    from hermes_cli import models as mod

    fp = mod._credential_fingerprint(provider)
    mod._store_cache_entry(provider, mod._cache_entry(fp, model_ids))
    return fp


def _isolate_home(tmp_path: Path, monkeypatch) -> Path:
    home = tmp_path / "hermes_home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    return home


def test_counted_same_account_select_keeps_warm_catalog(tmp_path, monkeypatch):
    from agent.credential_pool import load_pool
    from hermes_cli import models as mod

    home = _isolate_home(tmp_path, monkeypatch)
    _write_auth(home / "auth.json", {
        "deepseek": [{"id": "acct-a", "source": "manual", "access_token": "sk-aa", "priority": 0}],
    })
    warm = ["deepseek-chat", "deepseek-reasoner"]
    fp_before = _seed_cache("deepseek", warm)

    pool = load_pool("deepseek")
    picked = pool.select()
    assert picked is not None and picked.id == "acct-a"
    assert mod._credential_fingerprint("deepseek") == fp_before
    with patch.object(mod, "_spawn_swr_refresh") as spawn:
        assert mod.cached_provider_model_ids("deepseek", non_blocking=True) == warm
    spawn.assert_not_called()


def test_unrelated_provider_pool_write_keeps_warm_catalog(tmp_path, monkeypatch):
    from agent.credential_pool import load_pool
    from hermes_cli import models as mod

    home = _isolate_home(tmp_path, monkeypatch)
    _write_auth(home / "auth.json", {
        "deepseek": [{"id": "acct-a", "source": "manual", "access_token": "sk-aa", "priority": 0}],
        "xai-oauth": [{"id": "xai-1", "source": "device_code", "access_token": "xai-tok-1", "priority": 0}],
    })
    warm = ["deepseek-chat", "deepseek-reasoner"]
    fp_before = _seed_cache("deepseek", warm)

    other_pool = load_pool("xai-oauth")
    assert other_pool.select() is not None
    assert mod._credential_fingerprint("deepseek") == fp_before
    with patch.object(mod, "_spawn_swr_refresh") as spawn:
        assert mod.cached_provider_model_ids("deepseek", non_blocking=True) == warm
    spawn.assert_not_called()


def test_401_rotation_invalidates_prior_accounts_catalog(tmp_path, monkeypatch):
    from agent.credential_pool import load_pool
    from hermes_cli import models as mod

    home = _isolate_home(tmp_path, monkeypatch)
    _write_auth(home / "auth.json", {
        "deepseek": [
            {"id": "acct-a", "source": "manual", "access_token": "sk-aa", "priority": 0},
            {"id": "acct-b", "source": "manual", "access_token": "sk-bb", "priority": 1},
        ],
    })
    warm_a = ["deepseek-account-a-only"]
    fp_before = _seed_cache("deepseek", warm_a)

    pool = load_pool("deepseek")
    rotated = pool.mark_exhausted_and_rotate(status_code=401, credential_id="acct-a")
    assert rotated is not None and rotated.id == "acct-b"
    assert mod._api_key_credentials("deepseek")[0] == "sk-bb"
    assert mod._credential_fingerprint("deepseek") != fp_before
    with patch.object(mod, "_spawn_swr_refresh") as spawn:
        assert mod.cached_provider_model_ids("deepseek", non_blocking=True) == []
    spawn.assert_called_once_with("deepseek")


def test_sole_credential_429_cooldown_keeps_warm_catalog_while_401_dead_invalidates(tmp_path, monkeypatch):
    from agent.credential_pool import load_pool
    from hermes_cli import models as mod

    home = _isolate_home(tmp_path, monkeypatch)
    _write_auth(home / "auth.json", {
        "deepseek": [{"id": "acct-a", "source": "manual", "access_token": "sk-aa", "priority": 0}],
    })
    warm = ["deepseek-chat", "deepseek-reasoner"]
    fp_before = _seed_cache("deepseek", warm)

    pool = load_pool("deepseek")
    pool.mark_exhausted_and_rotate(status_code=429, credential_id="acct-a")
    assert mod._api_key_credentials("deepseek")[0] == "sk-aa"
    assert mod._credential_fingerprint("deepseek") == fp_before
    with patch.object(mod, "_spawn_swr_refresh") as spawn:
        assert mod.cached_provider_model_ids("deepseek", non_blocking=True) == warm
    spawn.assert_not_called()

    # Permanent 401/dead failure on the sole credential must invalidate.
    pool.mark_exhausted_and_rotate(status_code=401, credential_id="acct-a")
    assert mod._credential_fingerprint("deepseek") != fp_before
    with patch.object(mod, "_spawn_swr_refresh") as spawn:
        assert mod.cached_provider_model_ids("deepseek", non_blocking=True) == []
    spawn.assert_called_once_with("deepseek")


def test_multi_account_429_rotation_invalidates_and_model_cooldown_stays_warm(tmp_path, monkeypatch):
    from agent.credential_pool import load_pool
    from hermes_cli import models as mod

    home = _isolate_home(tmp_path, monkeypatch)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    _write_auth(home / "auth.json", {
        "anthropic": [
            {"id": "ant-a", "source": "manual", "auth_type": "api_key", "access_token": "sk-ant-api03-aa", "priority": 0},
        ],
        "deepseek": [
            {"id": "acct-a", "source": "manual", "access_token": "sk-aa", "priority": 0},
            {"id": "acct-b", "source": "manual", "access_token": "sk-bb", "priority": 1},
        ],
    })

    # Per-model 429 on Anthropic benches only that model; ant-a still serves the provider catalog.
    ant_fp = _seed_cache("anthropic", ["claude-sonnet-4-6"])
    ant_pool = load_pool("anthropic")
    ant_pool.mark_exhausted_and_rotate(status_code=429, credential_id="ant-a", model="claude-sonnet-4-6")
    assert mod._credential_fingerprint("anthropic") == ant_fp

    # Credential-wide 429 rotates serving credential from acct-a to acct-b, so the catalog must invalidate.
    ds_fp = _seed_cache("deepseek", ["deepseek-chat", "deepseek-reasoner"])
    ds_pool = load_pool("deepseek")
    rotated = ds_pool.mark_exhausted_and_rotate(status_code=429, credential_id="acct-a")
    assert rotated is not None and rotated.id == "acct-b"
    assert mod._credential_fingerprint("deepseek") != ds_fp
    with patch.object(mod, "_spawn_swr_refresh") as spawn:
        assert mod.cached_provider_model_ids("deepseek", non_blocking=True) == []
    spawn.assert_called_once_with("deepseek")


def test_borrowed_global_root_pool_rotation_invalidates_named_profile(tmp_path, monkeypatch):
    from agent.credential_pool import load_pool
    from hermes_cli import models as mod

    root_home = tmp_path / "hermes_root"
    profile_home = root_home / "profiles" / "worker"
    root_home.mkdir(parents=True, exist_ok=True)
    profile_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    _write_auth(root_home / "auth.json", {
        "deepseek": [
            {"id": "acct-a", "source": "manual", "access_token": "sk-aa", "priority": 0},
            {"id": "acct-b", "source": "manual", "access_token": "sk-bb", "priority": 1},
        ],
    })
    _write_auth(profile_home / "auth.json", {})

    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    warm_a = ["deepseek-account-a-only"]
    fp_before = _seed_cache("deepseek", warm_a)

    # Rotate on the global root; the named profile borrowing it must see the new serving account.
    monkeypatch.setenv("HERMES_HOME", str(root_home))
    root_pool = load_pool("deepseek")
    rotated = root_pool.mark_exhausted_and_rotate(status_code=401, credential_id="acct-a")
    assert rotated is not None and rotated.id == "acct-b"

    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    assert mod._credential_fingerprint("deepseek") != fp_before
    with patch.object(mod, "_spawn_swr_refresh") as spawn:
        assert mod.cached_provider_model_ids("deepseek", non_blocking=True) == []
    spawn.assert_called_once_with("deepseek")
