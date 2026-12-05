"""Vault blob-envelope contracts.

Part 1: ``VaultStore._read_all`` must surface every decryptable-but-malformed
vault file as ``VaultError`` so callers that catch ``VaultError`` (the ``hermes
vault`` commands, ``vault.*`` RPC handlers) get the designed error path instead
of a raw traceback. Corruption arrives via partial-write survivors, manual
edits of the envelope, or format drift.

Part 2: the Fernet -> AES-256-GCM envelope move. The same key material must
decrypt the legacy Fernet envelope (0x80) and the AES-256-GCM envelope (0x81),
and a legacy blob must be re-encrypted in place on the next read.
"""

import json

import pytest
from cryptography.fernet import Fernet

from agent.vault_store import VaultError, VaultStore


def _corrupt(store: VaultStore, payload: bytes) -> None:
    store._vault_path.write_bytes(
        Fernet(store._key_path.read_bytes().strip()).encrypt(payload)
    )


def _legacy_seal(store: VaultStore, payload: bytes) -> None:
    """Write ``payload`` the way the pre-AES-256-GCM vault did (Fernet envelope)."""
    store._vault_path.write_bytes(
        Fernet(store._key_path.read_bytes().strip()).encrypt(payload)
    )


def _store(tmp_path) -> VaultStore:
    store = VaultStore(tmp_path / "vault")
    store.add_item(
        "login",
        "Example login",
        {"identifier_type": "email", "identifier": "u@example.com", "password": "pw"},
        origin="https://example.com",
    )
    return store


@pytest.mark.parametrize(
    "op",
    ["list_items", "get_meta", "remove_item", "resolve_secret", "add_item"],
)
def test_corrupt_vault_raises_vault_error_on_every_reader(tmp_path, op):
    """Every ``_read_all`` consumer must see the same VaultError contract so
    callers that catch VaultError all get the designed error path."""
    store = _store(tmp_path)
    _corrupt(store, b"{not json")
    call = {
        "list_items": lambda: store.list_items(),
        "get_meta": lambda: store.get_meta("vault_x"),
        "remove_item": lambda: store.remove_item("vault_x"),
        "resolve_secret": lambda: store.resolve_secret("vault_x"),
        "add_item": lambda: store.add_item(
            "login",
            "x",
            {"identifier_type": "email", "identifier": "u", "password": "p"},
            origin="https://x.example",
        ),
    }[op]
    with pytest.raises(VaultError):
        call()


def test_new_writes_use_aes256gcm_envelope(tmp_path):
    """Every write lands the 0x81 (AES-256-GCM) envelope, not Fernet's 0x80."""
    store = _store(tmp_path)
    assert store._vault_path.read_bytes()[:1] == b"\x81"


def test_legacy_fernet_envelope_still_decrypts_and_upgrades(tmp_path):
    """A vault written by the pre-upgrade code (Fernet envelope, same key material)
    decrypts unchanged and is re-encrypted under AES-256-GCM on the next read."""
    store = _store(tmp_path)
    items = json.dumps({"version": 1, "items": [
        {"id": "vault_abc", "kind": "login", "label": "Old", "origin": "https://old.example",
         "created_at": "2026-01-01T00:00:00+00:00", "identifier_type": "email",
         "identifier": "x@old.example", "secret": {"password": "legacy-pw"}},
    ]}).encode("utf-8")
    _legacy_seal(store, items)
    assert store._vault_path.read_bytes()[:1] == b"g"  # fixture really is legacy

    metas = store.list_items()
    assert [(m.id, m.label) for m in metas] == [("vault_abc", "Old")]
    assert store.resolve_secret("vault_abc") == {"password": "legacy-pw"}
    # Upgraded in place, same file, same key, new envelope.
    assert store._vault_path.read_bytes()[:1] == b"\x81"
    assert store.list_items()[0].id == "vault_abc"  # the upgraded blob opens with the same key


def test_wrong_key_fails_on_both_envelopes(tmp_path):
    """A key that does not open the vault fails under BOTH envelopes (key
    migration paths rely on ``_decrypts`` refusing a wrong key)."""
    store = _store(tmp_path)
    wrong_key = Fernet.generate_key()
    assert store._decrypts(wrong_key) is False

    legacy = json.dumps({"version": 1, "items": []}).encode("utf-8")
    store._vault_path.write_bytes(Fernet(wrong_key).encrypt(legacy))
    assert store._decrypts(store._key_path.read_bytes().strip()) is False


def test_legacy_fernet_generated_key_still_opens_upgraded_vault(tmp_path):
    """A vault.key restored from an old backup (Fernet.generate_key output) keeps
    opening the vault after the envelope upgrade — the key format never changed."""
    store = VaultStore(tmp_path / "vault")
    store._key_path.parent.mkdir(parents=True)
    store._key_path.write_bytes(Fernet.generate_key())  # e.g. restored from an old backup
    store.add_item(
        "login", "Restored",
        {"identifier_type": "email", "identifier": "r@example.com", "password": "pw"},
        origin="https://restored.example",
    )
    assert store._vault_path.read_bytes()[:1] == b"\x81"
    assert store.resolve_secret(next(m.id for m in store.list_items())) == {"password": "pw"}


def test_upgrade_failure_keeps_working_vault(tmp_path):
    """If the in-place upgrade write fails, the legacy blob stays and the read
    still succeeds (the downgrade must never lose access)."""
    store = _store(tmp_path)
    items = json.dumps({"version": 1, "items": []}).encode("utf-8")
    _legacy_seal(store, items)

    from agent import vault_store

    real_atomic = vault_store.atomic_write_bytes

    def failing_write(path, *args, **kwargs):
        if path == store._vault_path:
            raise OSError("disk full")
        return real_atomic(path, *args, **kwargs)

    vault_store.atomic_write_bytes = failing_write
    try:
        assert store.list_items() == []  # read succeeds despite the failed upgrade
        assert store._vault_path.read_bytes()[:1] == b"g"  # untouched legacy blob
    finally:
        vault_store.atomic_write_bytes = real_atomic
