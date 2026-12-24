"""Per-call credential-pool and secret-snapshot read scope for model.options (nothing kept between calls)."""
from __future__ import annotations

import contextvars
import json
import threading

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
    caller_tid = threading.get_ident()
    counts = {"read_store_text": 0, "walk": 0, "load_env_file": 0}

    real_read = auth.read_store_text
    real_walk = secret_snapshot._walk
    real_env = profile_env.load_env_file

    def _cnt_read(*a, **k):
        if threading.get_ident() == caller_tid:
            counts["read_store_text"] += 1
        return real_read(*a, **k)

    def _cnt_walk(*a, **k):
        if threading.get_ident() == caller_tid:
            counts["walk"] += 1
        return real_walk(*a, **k)

    def _cnt_env(*a, **k):
        if threading.get_ident() == caller_tid:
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
    caller_tid = threading.get_ident()
    real_read = auth.read_store_text

    def _cnt(*a, **k):
        nonlocal reads
        if threading.get_ident() == caller_tid:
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


def test_locked_write_inside_scope_preserves_concurrent_signout_and_rotation(tmp_path, _isolate_hermes_home):
    from hermes_cli import auth, secret_snapshot
    from hermes_constants import get_hermes_home

    auth_file = get_hermes_home() / "auth.json"
    auth_file.write_text(json.dumps({
        "version": 1,
        "providers": {
            "openai-codex": {"auth_type": "oauth", "refresh_token": "rt-old"},
            "nous": {"auth_type": "oauth", "refresh_token": "nous-old"},
        },
        "credential_pool": {"openrouter": [{"id": "k1", "api_key": "sk-or-1"}]},
    }), encoding="utf-8")

    def _run_in_fresh_thread(fn):
        err: list[BaseException] = []

        def _target():
            try:
                fn()
            except BaseException as exc:  # pragma: no cover - surfaced below
                err.append(exc)

        t = threading.Thread(target=contextvars.Context().run, args=(_target,))
        t.start()
        t.join(timeout=5)
        assert not t.is_alive()
        assert not err, err[0]

    with secret_snapshot.credential_read_scope():
        # Prime the calling thread's memo before the concurrent changes.
        rows = auth.read_credential_pool("openrouter")
        assert len(rows) == 1

        # Concurrent thread signs out of openai-codex, rotates nous, and adds openai.
        def _external_update():
            auth.clear_provider_auth("openai-codex")
            data = json.loads(auth_file.read_text(encoding="utf-8"))
            data["providers"]["nous"]["refresh_token"] = "nous-new"
            data["providers"]["openai"] = {"auth_type": "api_key", "api_key": "sk-added"}
            auth_file.write_text(json.dumps(data), encoding="utf-8")

        _run_in_fresh_thread(_external_update)

        # Locked pool write must re-read from disk and keep every concurrent update.
        auth.write_credential_pool("openrouter", rows)
        with auth._provider_state_transaction("nous") as (_store, state, _source_path):
            assert state["refresh_token"] == "nous-new"
            # Re-entrant lock acquisition must also read live from disk.
            with auth._auth_store_lock():
                assert auth._load_auth_store()["providers"]["nous"]["refresh_token"] == "nous-new"
        # Nested credential_read_scope inside a held lock must still bypass the memo.
        with auth._auth_store_lock():
            with secret_snapshot.credential_read_scope():
                assert "openai-codex" not in auth._load_auth_store()["providers"]

    final = json.loads(auth_file.read_text(encoding="utf-8"))
    assert "openai-codex" not in final["providers"], "signed-out login restored by locked write"
    assert final["providers"]["nous"]["refresh_token"] == "nous-new"
    assert "openai" in final["providers"]


def test_model_options_concurrent_signout_not_restored(tmp_path, monkeypatch, _isolate_hermes_home):
    from hermes_cli import auth, inventory
    from hermes_constants import get_hermes_home

    auth_file = get_hermes_home() / "auth.json"
    auth_file.write_text(json.dumps({
        "version": 1,
        "providers": {"openai-codex": {"auth_type": "oauth", "refresh_token": "rt-old"}},
        "credential_pool": {"openrouter": [{"id": "k1", "api_key": "sk-or-1"}]},
    }), encoding="utf-8")

    real_apply = inventory._apply_limits

    def _signout_then_write(rows):
        pool_rows = auth.read_credential_pool("openrouter")
        t = threading.Thread(target=contextvars.Context().run, args=(auth.clear_provider_auth, "openai-codex"))
        t.start()
        t.join(timeout=5)
        auth.write_credential_pool("openrouter", pool_rows)
        return real_apply(rows)

    monkeypatch.setattr(inventory, "_apply_limits", _signout_then_write)
    inventory.build_model_options_payload(inventory.load_picker_context())
    final = json.loads(auth_file.read_text(encoding="utf-8"))
    assert "openai-codex" not in final["providers"], f"signed-out login restored: {list(final['providers'])}"


def test_copied_context_worker_reads_live_during_and_after_scope(tmp_path, _isolate_hermes_home):
    from hermes_cli import auth, secret_snapshot
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    auth_file = home / "auth.json"
    env_file = home / ".env"
    auth_file.write_text(json.dumps({
        "version": 1,
        "providers": {"openai-codex": {"auth_type": "oauth", "refresh_token": "rt-old"}},
    }), encoding="utf-8")
    env_file.write_text("SCOPED_WORKER_KEY=old-key\n", encoding="utf-8")

    captured_ctx: list[contextvars.Context] = []
    worker_during: dict[str, object] = {}
    worker_after: dict[str, object] = {}

    def _probe(out: dict[str, object]):
        out["refresh"] = auth._load_auth_store()["providers"]["openai-codex"]["refresh_token"]
        out["env"] = secret_snapshot.current_profile_secret_snapshot().values.get("SCOPED_WORKER_KEY")
        out["load_env"] = secret_snapshot.should_load_scoped_env(str(env_file))

    with secret_snapshot.credential_read_scope():
        assert auth._load_auth_store()["providers"]["openai-codex"]["refresh_token"] == "rt-old"
        assert secret_snapshot.current_profile_secret_snapshot().values.get("SCOPED_WORKER_KEY") == "old-key"
        assert secret_snapshot.should_load_scoped_env(str(env_file)) is True
        assert secret_snapshot.should_load_scoped_env(str(env_file)) is False

        captured = contextvars.copy_context()
        captured_ctx.append(contextvars.copy_context())

        # Peer rotates refresh token and edits .env while parent scope is still active.
        auth_file.write_text(json.dumps({
            "version": 1,
            "providers": {"openai-codex": {"auth_type": "oauth", "refresh_token": "rt-mid"}},
        }), encoding="utf-8")
        env_file.write_text("SCOPED_WORKER_KEY=mid-key\n", encoding="utf-8")

        t = threading.Thread(target=captured.run, args=(_probe, worker_during))
        t.start()
        t.join(timeout=5)
        assert worker_during == {"refresh": "rt-mid", "env": "mid-key", "load_env": True}

        # Worker invalidating inside its copied context must NOT clear the parent's memo.
        t_inv = threading.Thread(target=captured.run, args=(secret_snapshot.invalidate_scoped_auth,))
        t_inv.start()
        t_inv.join(timeout=5)
        assert auth._load_auth_store()["providers"]["openai-codex"]["refresh_token"] == "rt-old"

    # After parent scope exits, rotate again and run a worker + same-thread copied context.
    auth_file.write_text(json.dumps({
        "version": 1,
        "providers": {"openai-codex": {"auth_type": "oauth", "refresh_token": "rt-new"}},
    }), encoding="utf-8")
    env_file.write_text("SCOPED_WORKER_KEY=new-key\n", encoding="utf-8")

    t2 = threading.Thread(target=captured_ctx[0].run, args=(_probe, worker_after))
    t2.start()
    t2.join(timeout=5)
    assert worker_after == {"refresh": "rt-new", "env": "new-key", "load_env": True}

    same_thread_after: dict[str, object] = {}
    captured_ctx[0].run(_probe, same_thread_after)
    assert same_thread_after == {"refresh": "rt-new", "env": "new-key", "load_env": True}
