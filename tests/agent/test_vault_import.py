"""Bulk login import: exact (normalized origin, identifier) dedupe, one batch
write, counters-only output, and never echoing passwords."""

from __future__ import annotations

import argparse
import json
import logging

import pytest

from agent.vault_import import (
    ImportCounters,
    _infer_identifier_type,
    import_from_bitwarden,
    import_from_json,
    import_logins,
    load_json_export,
)
from agent.vault_store import VaultError, VaultStore


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))


def _store(tmp_path) -> VaultStore:
    return VaultStore(tmp_path / "vault")


def _bw_login(name, username, password, uris, *, totp=None, match=None):
    return {
        "type": 1,
        "name": name,
        "login": {
            "username": username,
            "password": password,
            "totp": totp,
            "uris": [{"uri": u, **({"match": match} if match is not None else {})} for u in uris],
        },
    }


def test_bitwarden_import_dedupes_normalized_origin_and_identifier(tmp_path, monkeypatch):
    store = _store(tmp_path)
    writes = []
    original_write = store._write_all
    monkeypatch.setattr(store, "_write_all", lambda items: (writes.append(len(items)), original_write(items)))

    raw = [
        _bw_login("Example A", "a@example.com", "pw-alpha-1", ["https://Example.com:443/login"]),
        # same normalized origin + same identifier -> duplicate (first wins)
        _bw_login("Example A copy", "a@example.com", "pw-alpha-dup", ["https://example.com/other"]),
        # same origin, different identifier -> imported
        _bw_login("Example B", "b@example.com", "pw-beta-2", ["https://example.com"]),
        # same identifier, different origin -> imported
        _bw_login("Other", "a@example.com", "pw-gamma-3", ["https://other.example:8443/x"]),
        # Bitwarden URI match "Never" is not a fill target
        _bw_login("No fill", "n@example.com", "pw-never-4", ["https://never.example"], match=5),
        {"type": 1, "name": "No origin", "login": {"username": "u", "password": "pw", "uris": []}},
        {"type": 1, "name": "No password", "login": {"username": "u", "password": "", "uris": [{"uri": "https://x.example"}]}},
        {"type": 1, "name": "No username", "login": {"username": "", "password": "pw", "uris": [{"uri": "https://x.example"}]}},
        {"type": 2, "name": "Card", "card": {"number": "4111111111111111"}},
    ]

    counters = import_logins(raw, source="bitwarden", store=store)

    assert counters == ImportCounters(
        source_items=8, imported=3, duplicates=1,
        skipped_no_origin=2, skipped_incomplete=2, invalid=0,
    )
    assert len(writes) == 1, "the whole batch must be one locked read-modify-write"
    assert len(store.list_items()) == 3
    stored = {(m.origin, m.identifier): m for m in store.list_items()}
    assert set(stored) == {
        ("https://example.com", "a@example.com"),
        ("https://example.com", "b@example.com"),
        ("https://other.example:8443", "a@example.com"),
    }
    assert stored[("https://example.com", "a@example.com")].identifier_type == "email"
    # The duplicate did not overwrite the first password.
    first = stored[("https://example.com", "a@example.com")]
    assert store.resolve_secret(first.id)["password"] == "pw-alpha-1"


def test_generic_json_import_is_idempotent_and_batches_once(tmp_path, monkeypatch):
    store = _store(tmp_path)
    writes = []
    original_write = store._write_all
    monkeypatch.setattr(store, "_write_all", lambda items: (writes.append(len(items)), original_write(items)))
    data = {
        "logins": [
            {"name": "GitHub", "url": "https://GitHub.com:443/session", "username": "octo", "password": "pw-gh-1"},
            {"name": "GitHub dup", "url": "https://github.com/login", "username": "octo", "password": "pw-gh-dup"},
            {"name": "Missing pw", "url": "https://github.com", "username": "someone"},
            {"name": "Missing url", "username": "someone", "password": "pw-x"},
        ]
    }

    first = import_logins(data, source="json", store=store)
    assert first == ImportCounters(source_items=4, imported=1, duplicates=1, skipped_no_origin=1, skipped_incomplete=1)
    assert len(writes) == 1
    assert len(store.list_items()) == 1
    assert store.resolve_secret(store.list_items()[0].id)["password"] == "pw-gh-1"

    second = import_logins(data, source="json", store=store)
    assert second.imported == 0 and second.duplicates == 2
    assert len(writes) == 1, "a fully duplicate run must not rewrite the vault"
    assert len(store.list_items()) == 1


def test_generic_json_accepts_flat_list_and_bitwarden_shaped_items(tmp_path):
    store = _store(tmp_path)
    data = [
        {"label": "Mail", "origin": "https://mail.example/path", "email": "me@example.com", "pass": "pw-mail-1"},
        {"name": "Phone", "url": "https://bank.example", "identifier": "+33 6 12 34 56 78", "password": "pw-bank-2"},
        _bw_login("Bw shaped", "bwuser", "pw-bw-3", ["https://bw.example"]),
    ]
    counters = import_logins(data, source="json", store=store)
    assert counters.imported == 3
    metas = {m.label: m for m in store.list_items()}
    assert metas["Mail"].origin == "https://mail.example"
    assert metas["Mail"].identifier_type == "email"
    assert metas["Phone"].identifier_type == "phone"
    assert metas["Bw shaped"].identifier_type == "username"


def test_invalid_otp_is_counted_without_aborting_the_batch(tmp_path):
    store = _store(tmp_path)
    raw = [
        _bw_login("Bad otp", "bad@example.com", "pw-bad-1", ["https://bad.example"], totp="not base32!"),
        _bw_login("Good otp", "good@example.com", "pw-good-1", ["https://good.example"],
                  totp="JBSWY3DPEHPK3PXP"),
    ]
    counters = import_logins(raw, source="bitwarden", store=store)
    assert counters.imported == 1 and counters.invalid == 1
    metas = store.list_items()
    assert [m.label for m in metas] == ["Good otp"]
    assert metas[0].has_otp is True


def test_import_never_logs_or_exposes_passwords(tmp_path, caplog, capsys):
    store = _store(tmp_path)
    secret = "SUPER-SECRET-PASSWORD-9f3a"
    data = [_bw_login("Site", "who@example.com", secret, ["https://site.example"])]
    with caplog.at_level(logging.DEBUG):
        counters = import_logins(data, source="bitwarden", store=store)
    assert counters.imported == 1
    assert secret not in caplog.text
    assert secret not in capsys.readouterr().out
    assert secret not in repr(store.list_items())
    assert secret not in str(store.list_items())
    # The password is present only inside the encrypted payload, resolved server-side.
    assert store.resolve_secret(store.list_items()[0].id)["password"] == secret


def test_bitwarden_source_requires_unlocked_cli_and_uses_export(tmp_path):
    store = _store(tmp_path)

    class Locked:
        def is_unlocked(self):
            return False

        def export_items(self):  # pragma: no cover - must not be called
            raise AssertionError("locked backend must not export")

    with pytest.raises(VaultError, match="locked"):
        import_from_bitwarden(store=store, backend=Locked())

    class Unlocked:
        def is_unlocked(self):
            return True

        def export_items(self):
            return [_bw_login("Site", "u", "pw-export-1", ["https://site.example"])]

    counters = import_from_bitwarden(store=store, backend=Unlocked())
    assert counters.imported == 1
    assert store.list_items()[0].origin == "https://site.example"


def test_load_json_export_rejects_missing_invalid_and_encrypted(tmp_path):
    with pytest.raises(VaultError, match="not found"):
        load_json_export(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(VaultError, match="not valid JSON"):
        load_json_export(bad)
    enc = tmp_path / "enc.json"
    enc.write_text(json.dumps({"encrypted": True, "data": "x"}), encoding="utf-8")
    with pytest.raises(VaultError, match="encrypted"):
        import_from_json(enc, store=_store(tmp_path))


def test_cli_import_prints_counters_only(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    export = tmp_path / "export.json"
    secret = "CLI-SECRET-77"
    export.write_text(json.dumps([
        {"name": "Site A", "url": "https://a.example", "username": "u-a", "password": secret},
        {"name": "Site A dup", "url": "https://a.example:443/x", "username": "u-a", "password": "another-secret"},
    ]), encoding="utf-8")

    from hermes_cli.subcommands.vault import build_vault_parser

    parser = argparse.ArgumentParser(prog="hermes")
    build_vault_parser(parser.add_subparsers())
    args = parser.parse_args(["vault", "import", "json", str(export)])
    args.func(args)

    out = capsys.readouterr().out
    assert "source_items=2 imported=1 duplicates=1" in out
    assert secret not in out and "another-secret" not in out and "u-a" not in out
    assert len(VaultStore().list_items()) == 1


def test_infer_identifier_type():
    assert _infer_identifier_type("a@example.com") == "email"
    assert _infer_identifier_type("+33 6 12 34 56 78") == "phone"
    assert _infer_identifier_type("octocat") == "username"
