"""Two pool instances refreshing one Codex ``manual:device_code`` row (#139727).

``manual:*`` rows never write back to the auth.json singleton (#39236), so a pool instance
that waited on the store lock while a peer (another process, or the auxiliary client's own
pool in the same gateway) rotated the row never saw the new pair: it POSTed the consumed
refresh token, took ``refresh_token_reused`` as terminal and marked the login DEAD.
"""

from __future__ import annotations

import base64
import json
import threading
import time

import hermes_cli.auth as auth_mod
from hermes_cli.auth import AuthError


def _jwt(expires_in: float) -> str:
    def part(payload: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    claims = {"exp": time.time() + expires_in, "sub": "user-m",
              "https://api.openai.com/auth": {"chatgpt_account_id": "acct-m"}}
    return f"{part({'alg': 'none'})}.{part(claims)}.sig"


def test_second_pool_instance_adopts_the_peer_rotation_instead_of_replaying(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openai-codex": [
        {"id": "m", "label": "m", "auth_type": "oauth", "priority": 0, "source": "manual:device_code",
         "access_token": _jwt(-60), "refresh_token": "RT-0"}]}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    posted: list[str] = []

    def refresh_once(access_token, refresh_token, **_kw):
        if refresh_token in posted:
            raise AuthError("refresh_token_reused", provider="openai-codex", code="codex_refresh_failed",
                            relogin_required=True)
        posted.append(refresh_token)
        return {"access_token": _jwt(7200), "refresh_token": refresh_token + "-next"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", refresh_once)
    from agent.credential_pool import load_pool
    first, second = load_pool("openai-codex"), load_pool("openai-codex")  # both hold RT-0 in memory

    assert first.select().refresh_token == "RT-0-next"
    adopted = second.select()

    assert posted == ["RT-0"]
    assert adopted is not None and adopted.refresh_token == "RT-0-next"
    row = json.loads((home / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]["openai-codex"][0]
    assert (row["refresh_token"], row.get("last_status")) == ("RT-0-next", "ok")


def test_a_failed_save_does_not_make_the_sync_replay_the_spent_token(tmp_path, monkeypatch):
    """A borrowed row whose write-through failed keeps its rotated pair; the older disk row is not a peer's."""
    root = tmp_path / "hermes-root"  # not $HOME/.hermes: the pytest seat-belt blocks root writes there
    profile = root / "profiles" / "coder"
    profile.mkdir(parents=True)
    (tmp_path / "fakehome").mkdir()
    (root / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openai-codex": [
        {"id": "m", "label": "m", "auth_type": "oauth", "priority": 0, "source": "manual:device_code",
         "access_token": _jwt(-60), "refresh_token": "RT-0"}]}}), encoding="utf-8")
    (profile / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {}}), encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("HERMES_HOME", str(profile))
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    monkeypatch.setattr(auth_mod, "_global_auth_store_cache", None)
    posted: list[str] = []

    def refresh_once(access_token, refresh_token, **_kw):
        if refresh_token in posted:
            raise AuthError("refresh_token_reused", provider="openai-codex", code="codex_refresh_failed",
                            relogin_required=True)
        posted.append(refresh_token)
        return {"access_token": _jwt(7200), "refresh_token": refresh_token + "-next"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", refresh_once)
    real_write = auth_mod.atomic_json_write
    failing = {"on": False}

    def disk_full(*args, **kwargs):
        if failing["on"]:
            raise OSError(28, "No space left on device")
        return real_write(*args, **kwargs)

    monkeypatch.setattr(auth_mod, "atomic_json_write", disk_full)
    from agent.credential_pool import load_pool
    pool = load_pool("openai-codex")
    failing["on"] = True
    assert pool.select().refresh_token == "RT-0-next"  # rotated in memory; the root write-through failed
    failing["on"] = False

    refreshed = pool.try_refresh_current()

    assert posted == ["RT-0", "RT-0-next"]
    assert refreshed is not None and refreshed.refresh_token == "RT-0-next-next"


def test_a_deferred_refresh_never_deadlocks_a_pool_lock_holder_waiting_for_the_store(tmp_path, monkeypatch):
    """A select() waiting for the store lock under the pool lock while a deferred refresh POSTs (ABBA)."""
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openai-codex": [
        {"id": "m", "label": "m", "auth_type": "oauth", "priority": 0, "source": "manual:device_code",
         "access_token": _jwt(-60), "refresh_token": "RT-0"}]}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    posting, release, posted = threading.Event(), threading.Event(), []

    def slow_refresh(access_token, refresh_token, **_kw):
        posted.append(refresh_token)
        posting.set()
        release.wait(10)
        return {"access_token": _jwt(7200), "refresh_token": refresh_token + "-next"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", slow_refresh)
    contended, real_contention = threading.Event(), auth_mod._is_lock_contention

    def noting_contention(exc):  # a thread is polling for the store lock the refresher holds
        if hit := real_contention(exc):
            contended.set()
        return hit

    monkeypatch.setattr(auth_mod, "_is_lock_contention", noting_contention)
    from agent.credential_pool import load_pool
    pool = load_pool("openai-codex")
    picked, errors = [], []

    def select():
        try:
            picked.append(pool.select())
        except Exception as exc:  # the old ABBA ended in the waiter's TimeoutError
            errors.append(exc)

    refresher, waiter = threading.Thread(target=select, daemon=True), threading.Thread(target=select, daemon=True)
    refresher.start()
    assert posting.wait(5)  # the deferred refresh holds the store lock across its POST
    waiter.start()
    assert contended.wait(5)  # the second select holds the pool lock and waits for the store lock
    release.set()
    refresher.join(8)
    waiter.join(8)

    assert not refresher.is_alive() and not waiter.is_alive() and errors == []
    assert posted == ["RT-0"] and [e.refresh_token for e in picked] == ["RT-0-next", "RT-0-next"]
