"""Security boundaries for the persisted Bitwarden browser-vault bridge.

Persisted Bitwarden items are HTTPS-only. HTTP URI entries are intentionally not
fill targets, even when Bitwarden stores them.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from contextlib import contextmanager
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from agent.vault_backends.bitwarden import BitwardenLoginBackend
from agent.vault_backends.base import UnlockRequired
from agent.vault_store import ExternalSession, VaultError, VaultStore


def _restored_process_attempt(base: str, ready, proceed, result) -> None:
    """Process A: restore, then attempt an actual backend call after process B revokes."""
    from agent.vault_backends import bitwarden, unlock

    store = VaultStore(Path(base))
    backend = BitwardenLoginBackend()
    backend._bw = lambda: Path("bw")
    bitwarden.get_vault_store = lambda: store
    unlock._tokens = unlock._token_store()

    def _bw(args, **_kwargs):
        if args[1] == "status":
            return SimpleNamespace(returncode=0, stdout="{}", stderr="")
        result.put("bw_invoked")
        return SimpleNamespace(returncode=0, stdout="[]", stderr="")

    bitwarden.run_cli = _bw
    assert backend._restore_persisted_session()
    session = store.load_external_session("bitwarden")
    assert session is not None
    ready.put(session.epoch)
    proceed.get(timeout=10)
    try:
        backend._run("list", "items")
    except UnlockRequired:
        result.put("refused")


def _revoke_process(base: str, result) -> None:
    store = VaultStore(Path(base))
    result.put(store.revoke_external_session("bitwarden"))


def test_persisted_session_is_encrypted_expires_and_can_be_revoked(tmp_path):
    store = VaultStore(tmp_path)
    token = "bw-session-token-that-must-not-leak"
    now = 2_000_000_000.0
    epoch = store.external_session_epoch("bitwarden")

    assert store.store_external_session("bitwarden", token, expected_epoch=epoch, ttl_s=60, now=now)

    session = store.load_external_session("bitwarden", now=now + 59)
    assert session is not None
    assert session.token == token
    assert session.epoch == epoch
    assert token not in (tmp_path / "vault.json.enc").read_text(errors="ignore")
    assert store.load_external_session("bitwarden", now=now + 60) is None

    epoch = store.external_session_epoch("bitwarden")
    assert store.store_external_session("bitwarden", token, expected_epoch=epoch, ttl_s=60, now=now)
    store.revoke_external_session("bitwarden")
    assert store.load_external_session("bitwarden", now=now + 1) is None


def test_stale_epoch_cannot_restore_a_session_after_another_process_locks(tmp_path):
    store = VaultStore(tmp_path)
    now = 2_000_000_000.0
    stale_epoch = store.external_session_epoch("bitwarden")

    store.revoke_external_session("bitwarden")

    assert not store.store_external_session(
        "bitwarden", "late-token", expected_epoch=stale_epoch, ttl_s=60, now=now
    )
    assert store.load_external_session("bitwarden", now=now) is None


def test_session_api_refuses_ttls_over_24_hours(tmp_path):
    store = VaultStore(tmp_path)
    with pytest.raises(VaultError, match="24 hours"):
        store.store_external_session(
            "bitwarden", "token", expected_epoch=0, ttl_s=24 * 60 * 60 + 1, now=2_000_000_000.0
        )


def test_fresh_tui_vault_lock_revokes_persisted_bitwarden_without_backend_import(tmp_path):
    store = VaultStore(tmp_path / "vault")
    epoch = store.external_session_epoch("bitwarden")
    assert store.store_external_session("bitwarden", "synthetic-token", expected_epoch=epoch, ttl_s=60)

    env = {**os.environ, "HERMES_HOME": str(tmp_path)}
    script = """
import sys
import tui_gateway.server as srv
assert 'agent.vault_backends.bitwarden' not in sys.modules
result = srv._methods['vault.lock'](1, {'name': 'bitwarden'})
assert 'error' not in result, result
"""
    site_packages = Path(os.environ["PYTHONPATH"])
    runner = site_packages.parents[2] / "bin" / site_packages.parent.name
    subprocess.run([str(runner), "-c", script], env=env, check=True, capture_output=True, text=True, timeout=30)

    assert store.load_external_session("bitwarden") is None


def test_real_second_process_revocation_fences_a_restored_session_before_bw(tmp_path):
    store = VaultStore(tmp_path)
    now = 2_000_000_000.0
    epoch = store.external_session_epoch("bitwarden")
    assert store.store_external_session("bitwarden", "token", expected_epoch=epoch, ttl_s=60, now=now)

    ctx = multiprocessing.get_context("spawn")
    ready, proceed, result, revoked = (ctx.Queue() for _ in range(4))
    restored = ctx.Process(target=_restored_process_attempt, args=(str(tmp_path), ready, proceed, result))
    restored.start()
    assert ready.get(timeout=10) == epoch
    locker = ctx.Process(target=_revoke_process, args=(str(tmp_path), revoked))
    locker.start()
    locker.join(10)
    assert locker.exitcode == 0
    assert revoked.get(timeout=2) is True
    proceed.put(True)
    restored.join(10)
    assert restored.exitcode == 0
    assert result.get(timeout=2) == "refused"


def test_epoch_mismatch_drops_restored_memory_before_bw_invocation(monkeypatch):
    from agent.vault_backends import bitwarden, unlock

    @contextmanager
    def _stale_guard(*_args):
        yield False

    class _Store:
        def external_session_epoch_guard(self, *_args):
            return _stale_guard()

    called = []
    backend = BitwardenLoginBackend()
    monkeypatch.setattr(bitwarden, "get_vault_store", lambda: _Store())
    monkeypatch.setattr(bitwarden, "run_cli", lambda *_args, **_kwargs: called.append(True))
    monkeypatch.setattr(unlock, "_tokens", unlock._token_store())
    assert unlock.store_session_token("bitwarden", "restored", persistent_epoch=4)

    with pytest.raises(UnlockRequired):
        backend._run("list", "items")

    assert called == []
    assert unlock.get_session_token("bitwarden") is None


def test_lock_winning_restore_handshake_never_commits_memory(monkeypatch):
    from agent.vault_backends import bitwarden, unlock

    @contextmanager
    def _stale_guard(*_args):
        yield False

    class _Store:
        def load_external_session(self, _backend):
            return ExternalSession("restored", epoch=8, expires_at=2_000_000_100.0)

        def external_session_epoch_guard(self, *_args):
            return _stale_guard()

    called = []
    monkeypatch.setattr(bitwarden, "get_vault_store", lambda: _Store())
    monkeypatch.setattr(bitwarden, "run_cli", lambda *_args, **_kwargs: called.append(True))
    monkeypatch.setattr(unlock, "_tokens", unlock._token_store())

    assert not BitwardenLoginBackend()._restore_persisted_session()
    assert called == []
    assert unlock.get_session_token("bitwarden") is None


def test_bw_error_redacts_the_known_session_token(monkeypatch):
    from agent.vault_backends import bitwarden, unlock

    @contextmanager
    def _current_guard(*_args):
        yield True

    class _Store:
        def external_session_epoch_guard(self, *_args):
            return _current_guard()

    token = "known-bw-session-token"
    backend = BitwardenLoginBackend()
    monkeypatch.setattr(bitwarden, "get_vault_store", lambda: _Store())
    monkeypatch.setattr(bitwarden, "run_cli", lambda *_args, **_kwargs: SimpleNamespace(
        returncode=1, stdout="", stderr=f"Bitwarden rejected {token}"
    ))
    monkeypatch.setattr(unlock, "_tokens", unlock._token_store())
    assert unlock.store_session_token("bitwarden", token, persistent_epoch=4)

    with pytest.raises(RuntimeError) as exc:
        backend._run("list", "items")

    assert token not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)


def test_invalid_restored_token_is_revoked_before_bitwarden_is_declared_unlocked(monkeypatch):
    from agent.vault_backends import bitwarden, unlock

    @contextmanager
    def _current_guard(*_args):
        yield True

    class _Store:
        revoked = []

        def load_external_session(self, _backend):
            return ExternalSession("invalid-session", epoch=7, expires_at=2_000_000_100.0)

        def external_session_epoch_guard(self, _backend, epoch):
            assert epoch == 7
            return _current_guard()

        def revoke_external_session(self, backend, *, expected_epoch=None):
            self.revoked.append((backend, expected_epoch))
            return True

    store = _Store()
    monkeypatch.setattr(bitwarden, "get_vault_store", lambda: store)
    monkeypatch.setattr(bitwarden, "run_cli", lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout="", stderr=""))
    monkeypatch.setattr(BitwardenLoginBackend, "_bw", lambda _self: Path("bw"))
    monkeypatch.setattr(unlock, "_tokens", unlock._token_store())

    assert not BitwardenLoginBackend()._restore_persisted_session()
    assert store.revoked == [("bitwarden", 7)]
    assert not unlock.is_unlocked("bitwarden")


def test_bitwarden_only_exposes_https_origins(monkeypatch):
    backend = BitwardenLoginBackend()
    monkeypatch.setattr(backend, "is_unlocked", lambda: True)
    monkeypatch.setattr(
        backend,
        "_run",
        lambda *_args: json.dumps([
            {"id": "http", "type": 1, "name": "HTTP", "login": {"uris": [{"uri": "http://example.test"}]}},
            {"id": "https", "type": 1, "name": "HTTPS", "login": {"uris": [{"uri": "https://example.test/login"}]}},
        ]),
    )

    items = backend.list_items()

    assert [item.id for item in items] == ["bw:https"]
    assert items[0].allowed_origins == ("https://example.test",)


def test_unlock_error_redacts_master_password(monkeypatch):
    from agent import vault_backends
    from agent.vault_backends import unlock
    from tools import browser_vault_tool

    secret = "master-password-that-must-not-leak"

    class _Backend:
        name = "bitwarden"
        display_name = "Bitwarden"
        needs_unlock = True

        def is_unlocked(self):
            return False

        def unlock(self, _master):
            raise RuntimeError(f"Bitwarden rejected {secret}")

    monkeypatch.setattr(vault_backends, "enabled_backends", lambda: [_Backend()])
    monkeypatch.setattr(unlock, "can_prompt_here", lambda: True)
    monkeypatch.setattr(unlock, "get_unlock_prompt_callback", lambda: lambda *_args: secret)

    result = json.loads(browser_vault_tool.browser_vault_unlock("bitwarden"))

    assert result["error_type"] == "unlock_failed"
    assert secret not in result["error"]
    assert "[REDACTED]" in result["error"]
