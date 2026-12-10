"""Security boundaries for the persisted Bitwarden browser-vault bridge.

Persisted Bitwarden items are HTTPS-only. HTTP URI entries are intentionally not
fill targets, even when Bitwarden stores them.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.vault_backends.bitwarden import BitwardenLoginBackend
from agent.vault_store import ExternalSession, VaultError, VaultStore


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


def test_invalid_restored_token_is_revoked_before_bitwarden_is_declared_unlocked(monkeypatch):
    from agent import vault_backends
    from agent.vault_backends import bitwarden, unlock

    class _Store:
        revoked = []

        def load_external_session(self, _backend):
            return ExternalSession("invalid-session", epoch=7, expires_at=2_000_000_100.0)

        def external_session_epoch_is_current(self, _backend, epoch):
            return epoch == 7

        def revoke_external_session(self, backend, *, expected_epoch=None):
            self.revoked.append((backend, expected_epoch))
            return True

    store = _Store()
    monkeypatch.setattr(bitwarden, "get_vault_store", lambda: store)
    monkeypatch.setattr(bitwarden, "run_cli", lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout="", stderr=""))
    monkeypatch.setattr(unlock, "_tokens", unlock._token_store())
    monkeypatch.setattr(vault_backends, "enabled_backends", list)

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
