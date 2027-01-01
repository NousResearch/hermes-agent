"""Correctness regression tests: ``model.options`` reads credentials live (no per-call memo)."""
from __future__ import annotations

import base64
import contextvars
import json
import threading
import time

import pytest


def _fake_jwt(sub: str) -> str:
    def _enc(obj: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode("utf-8")).rstrip(b"=").decode("ascii")

    return f"{_enc({'alg': 'none'})}.{_enc({'sub': sub, 'exp': int(time.time()) + 86400})}.sig"


def _run_in_fresh_thread(fn, *args) -> None:
    err: list[BaseException] = []

    def _target() -> None:
        try:
            fn(*args)
        except BaseException as exc:  # pragma: no cover - surfaced below
            err.append(exc)

    thread = threading.Thread(target=contextvars.Context().run, args=(_target,))
    thread.start()
    thread.join(timeout=15)
    assert not thread.is_alive()
    assert not err, err[0]


def _login_store(slug: str, *, seeded: bool) -> dict:
    tokens = {"access_token": _fake_jwt(slug), "refresh_token": "rt-signed-out"}
    state = {
        "auth_mode": "chatgpt" if slug == "openai-codex" else "oauth_device_code",
        "last_refresh": "2026-12-24T00:00:00Z",
        "tokens": tokens,
    }
    rows = [{
        "id": "m1",
        "access_token": _fake_jwt("other"),
        "refresh_token": "rt-other",
        "auth_type": "oauth",
        "source": "manual:device_code",
        "priority": 0,
        "label": "other",
    }]
    if seeded:
        rows.append({
            "id": "d1",
            "auth_type": "oauth",
            "source": "device_code",
            "priority": 1,
            "label": "main",
            **tokens,
        })
    return {"version": 1, "active_provider": None, "providers": {slug: state}, "credential_pool": {slug: rows}}


@pytest.mark.parametrize("slug", ["openai-codex", "xai-oauth"])
@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize("suppress", [False, True])
def test_model_options_concurrent_signout_not_written_back(
    monkeypatch, _isolate_hermes_home, slug: str, seeded: bool, suppress: bool,
):
    from hermes_cli import auth, inventory
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    (home / "auth.json").write_text(json.dumps(_login_store(slug, seeded=seeded)), encoding="utf-8")

    real_apply = inventory._apply_limits

    def _signout_before_limits(rows):
        if suppress:
            _run_in_fresh_thread(auth.suppress_credential_source, slug, "device_code")
        _run_in_fresh_thread(auth.clear_provider_auth, slug)
        assert "rt-signed-out" not in (home / "auth.json").read_text(encoding="utf-8")
        return real_apply(rows)

    monkeypatch.setattr(inventory, "_apply_limits", _signout_before_limits)
    inventory.build_model_options_payload(inventory.load_picker_context())

    final = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    assert slug not in final.get("providers", {}), f"signed-out provider restored: {slug}"
    assert not final.get("credential_pool", {}).get(slug), f"signed-out pool rows restored: {final['credential_pool']}"


def test_model_options_first_time_unseeded_login_still_seeds(_isolate_hermes_home):
    from hermes_cli import inventory
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    (home / "auth.json").write_text(json.dumps(_login_store("openai-codex", seeded=False)), encoding="utf-8")
    inventory.build_model_options_payload(inventory.load_picker_context())

    rows = json.loads((home / "auth.json").read_text(encoding="utf-8"))["credential_pool"]["openai-codex"]
    assert {r["source"] for r in rows} == {"manual:device_code", "device_code"}


def test_model_options_removed_dotenv_key_not_seeded_from_snapshot(monkeypatch, _isolate_hermes_home):
    from hermes_cli import inventory
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    env_file = home / ".env"
    env_file.write_text("OPENROUTER_API_KEY=sk-or-removed\n", encoding="utf-8")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {}}), encoding="utf-8")

    real_apply = inventory._apply_limits

    def _remove_env_key(rows):
        env_file.write_text("", encoding="utf-8")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        return real_apply(rows)

    monkeypatch.setattr(inventory, "_apply_limits", _remove_env_key)
    inventory.build_model_options_payload(inventory.load_picker_context())
    assert "sk-or-removed" not in (home / "auth.json").read_text(encoding="utf-8")


def test_locked_write_preserves_concurrent_signout_and_rotation(_isolate_hermes_home):
    from hermes_cli import auth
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

    rows = auth.read_credential_pool("openrouter")
    assert len(rows) == 1

    def _external_update() -> None:
        auth.clear_provider_auth("openai-codex")
        data = json.loads(auth_file.read_text(encoding="utf-8"))
        data["providers"]["nous"]["refresh_token"] = "nous-new"
        data["providers"]["openai"] = {"auth_type": "api_key", "api_key": "sk-added"}
        auth_file.write_text(json.dumps(data), encoding="utf-8")

    _run_in_fresh_thread(_external_update)

    auth.write_credential_pool("openrouter", rows)
    with auth._provider_state_transaction("nous") as (_store, state, _source_path):
        assert state["refresh_token"] == "nous-new"

    final = json.loads(auth_file.read_text(encoding="utf-8"))
    assert "openai-codex" not in final["providers"]
    assert final["providers"]["nous"]["refresh_token"] == "nous-new"
    assert "openai" in final["providers"]


def test_copied_context_worker_reads_live_auth_and_env(_isolate_hermes_home):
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

    assert auth._load_auth_store()["providers"]["openai-codex"]["refresh_token"] == "rt-old"
    assert secret_snapshot.current_profile_secret_snapshot().values.get("SCOPED_WORKER_KEY") == "old-key"
    captured = contextvars.copy_context()

    auth_file.write_text(json.dumps({
        "version": 1,
        "providers": {"openai-codex": {"auth_type": "oauth", "refresh_token": "rt-new"}},
    }), encoding="utf-8")
    env_file.write_text("SCOPED_WORKER_KEY=new-key\n", encoding="utf-8")

    seen: dict[str, object] = {}

    def _probe() -> None:
        seen["refresh"] = auth._load_auth_store()["providers"]["openai-codex"]["refresh_token"]
        seen["env"] = secret_snapshot.current_profile_secret_snapshot().values.get("SCOPED_WORKER_KEY")

    thread = threading.Thread(target=captured.run, args=(_probe,))
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert seen == {"refresh": "rt-new", "env": "new-key"}
