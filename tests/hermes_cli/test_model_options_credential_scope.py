"""Per-call credential-pool and secret-snapshot read scope for model.options (nothing kept between calls)."""
from __future__ import annotations

import json

import pytest


def test_model_options_reads_auth_store_and_secret_snapshot_once_per_call(tmp_path, monkeypatch, _isolate_hermes_home):
    from hermes_cli import auth, inventory, profile_env, secret_snapshot
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    (home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {"openrouter": [{"id": "k1", "api_key": "sk-or-test-1"}]},
    }), encoding="utf-8")
    (home / ".env").write_text("NON_PROVIDER_FLAG=1\n", encoding="utf-8")

    ctx = inventory.load_picker_context()
    counts = {"read_store_text": 0, "walk": 0, "load_env_file": 0}

    real_read = auth.read_store_text
    real_walk = secret_snapshot._walk
    real_env = profile_env.load_env_file

    def _cnt_read(*a, **k):
        counts["read_store_text"] += 1
        return real_read(*a, **k)

    def _cnt_walk(*a, **k):
        counts["walk"] += 1
        return real_walk(*a, **k)

    def _cnt_env(*a, **k):
        counts["load_env_file"] += 1
        return real_env(*a, **k)

    monkeypatch.setattr(auth, "read_store_text", _cnt_read)
    monkeypatch.setattr(secret_snapshot, "_walk", _cnt_walk)
    monkeypatch.setattr(profile_env, "load_env_file", _cnt_env)

    res = inventory.build_model_options_payload(ctx)
    assert isinstance(res.get("providers"), list)
    assert counts["read_store_text"] <= 1, f"auth.json read {counts['read_store_text']} times in one call"
    assert counts["walk"] <= 1, f"secret snapshot built {counts['walk']} times in one call"
    assert counts["load_env_file"] <= 4, f".env loaded {counts['load_env_file']} times in one call"


def test_model_options_keeps_nothing_between_calls(tmp_path, monkeypatch, _isolate_hermes_home):
    from hermes_cli import auth, inventory, secret_snapshot
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    auth_file = home / "auth.json"
    env_file = home / ".env"
    auth_file.write_text(json.dumps({"version": 1, "providers": {}}), encoding="utf-8")
    env_file.write_text("", encoding="utf-8")

    reads = 0
    real_read = auth.read_store_text

    def _cnt(*a, **k):
        nonlocal reads
        reads += 1
        return real_read(*a, **k)

    monkeypatch.setattr(auth, "read_store_text", _cnt)
    ctx = inventory.load_picker_context()

    inventory.build_model_options_payload(ctx)
    first_reads = reads
    assert first_reads == 1
    assert secret_snapshot._CREDENTIAL_READ_SCOPE.get() is None

    # Mutate auth.json between calls; next call MUST re-read and reflect the new pool entry.
    seen_pools: list[int] = []
    real_apply = inventory._apply_limits

    def _spy_limits(rows):
        seen_pools.append(len(auth.read_credential_pool("openrouter")))
        return real_apply(rows)

    monkeypatch.setattr(inventory, "_apply_limits", _spy_limits)
    auth_file.write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {"openrouter": [{"id": "k2", "access_token": "sk-or-test-2", "auth_type": "api_key"}]},
    }), encoding="utf-8")

    r2 = inventory.build_model_options_payload(ctx)
    assert reads == first_reads + 1 or reads == first_reads + 2  # +2 only if load_pool normalizes and persists once
    assert seen_pools == [1]
    assert secret_snapshot._CREDENTIAL_READ_SCOPE.get() is None
    assert any(p.get("slug") == "openrouter" for p in r2["providers"])

    # Also verify .env edits between calls are visible in the next call.
    env_file.write_text("OPENROUTER_MARKER_TEST=after\n", encoding="utf-8")
    with secret_snapshot.credential_read_scope():
        assert secret_snapshot.current_profile_secret_snapshot().values.get("OPENROUTER_MARKER_TEST") == "after"

    # Exception inside build_model_options_payload must still clear the ContextVar.
    monkeypatch.setattr(inventory, "build_models_payload", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        inventory.build_model_options_payload(ctx)
    assert secret_snapshot._CREDENTIAL_READ_SCOPE.get() is None


def test_model_options_auth_save_invalidates_active_scope(tmp_path, _isolate_hermes_home):
    from hermes_cli import auth, secret_snapshot

    with secret_snapshot.credential_read_scope():
        s1 = auth._load_auth_store()
        assert "openai" not in s1.get("providers", {})
        s1["providers"]["openai"] = {"auth_type": "api_key", "api_key": "sk-new"}
        # Mutating the returned dict must NOT poison the active scope memo.
        assert "openai" not in auth._load_auth_store().get("providers", {})
        # Persisting via _save_auth_store MUST invalidate the active scope immediately.
        auth._save_auth_store(s1)
        assert "openai" in auth._load_auth_store().get("providers", {})
    assert secret_snapshot._CREDENTIAL_READ_SCOPE.get() is None
