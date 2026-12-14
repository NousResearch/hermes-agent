"""Tests: vault.* JSON-RPC handlers (tui_gateway/methods_vault.py).

The Desktop's Settings → Credential Vault panel. Contracts:
- vault.list returns metadata only — secret values must never appear in
  any response envelope;
- vault.add validates via VaultStore.add_item and surfaces clean,
  secret-free error messages;
- vault.remove reports {removed: bool} idempotently;
- vault.update edits a local item in place (blank secret fields keep the stored values).
"""

from __future__ import annotations

import json

import pytest

import tui_gateway.server as srv


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / ".hermes"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    return h


def _result(envelope):
    assert "error" not in envelope, envelope
    return envelope["result"]


def _error(envelope):
    assert "error" in envelope, envelope
    return envelope["error"]


_LOGIN_PARAMS = {
    "kind": "login",
    "label": "Example login",
    "origin": "https://example.com",
    "secret": {
        "identifier_type": "email",
        "identifier": "user@example.com",
        "password": "s3cret-pw-9000",
    },
}


def test_add_then_list_is_password_free(home):
    out = _result(srv._methods["vault.add"](1, dict(_LOGIN_PARAMS)))
    assert out["id"].startswith("vault_")
    # add's own envelope must not echo the secret back
    assert "s3cret-pw-9000" not in json.dumps(out)

    listed = _result(srv._methods["vault.list"](2, {}))
    assert len(listed["items"]) == 1
    item = listed["items"][0]
    assert item["id"] == out["id"]
    assert item["kind"] == "login"
    assert item["label"] == "Example login"
    assert item["origin"] == "https://example.com"
    assert item["created_at"]
    # Identifier is agent-visible metadata (design: only the password is secret).
    assert item["identifier"] == "user@example.com"
    assert item["identifier_type"] == "email"
    dumped = json.dumps(listed)
    assert "s3cret-pw-9000" not in dumped
    assert "password" not in dumped


def test_vault_list_runs_on_the_rpc_pool_not_the_request_reader():
    """``vault.list`` can now prepare the real-profile snapshot and launch Chrome (up to ~30 s) the
    first time the browser login source is listed, so it MUST be a long handler — otherwise it runs
    inline on the socket's ordered request lane and holds later requests (Stop included) behind that
    work. Regression guard for the snapshot-prepare change on the browser login source."""
    assert "vault.list" in srv._LONG_HANDLERS
    # The fill path stays long too (it round-trips page scripts through the renderer).
    assert "vault.preview.fill" in srv._LONG_HANDLERS


def test_add_validation_errors_are_clean(home):
    err = _error(
        srv._methods["vault.add"](
            1,
            {
                "kind": "login",
                "label": "no origin",
                "secret": {
                    "identifier_type": "email",
                    "identifier": "user@example.com",
                    "password": "s3cret-pw-9000",
                },
            },
        )
    )
    assert err["code"] == 5095
    assert "s3cret-pw-9000" not in json.dumps(err)

    err = _error(srv._methods["vault.add"](2, {"kind": "login", "label": "x"}))
    assert err["code"] == 5095

    err = _error(
        srv._methods["vault.add"](
            3, {"kind": "wat", "label": "x", "secret": {"password": "s3cret-pw-9000"}}
        )
    )
    assert err["code"] == 5095
    assert "s3cret-pw-9000" not in json.dumps(err)


def _sources_rows(home):
    out = _result(srv._methods["vault.sources"](90, {}))
    return {row["name"]: row for row in out["sources"]}


def test_enabling_a_detected_manager_reports_it_enabled(home, monkeypatch):
    """The Settings toggle and `hermes vault sources --enable` both clear the opt-out override;
    the shipped default must then agree with `is_enabled()`'s zero-config contract — an installed
    manager becomes a login source instead of silently staying off (#109546)."""
    monkeypatch.setattr(
        "agent.vault_backends.base.is_installed", lambda name: name == "bitwarden"
    )
    _result(
        srv._methods["vault.source.set"](80, {"name": "bitwarden", "enabled": True})
    )
    rows = _sources_rows(home)
    assert rows["bitwarden"]["installed"] is True
    assert rows["bitwarden"]["enabled"] is True


def test_disabling_a_manager_persists_the_opt_out(home, monkeypatch):
    monkeypatch.setattr(
        "agent.vault_backends.base.is_installed", lambda name: name == "bitwarden"
    )
    _result(
        srv._methods["vault.source.set"](81, {"name": "bitwarden", "enabled": False})
    )
    rows = _sources_rows(home)
    assert rows["bitwarden"]["installed"] is True
    assert rows["bitwarden"]["enabled"] is False


def test_a_refused_disable_leaves_the_manager_unlocked(home, monkeypatch):
    locked = []
    monkeypatch.setattr("agent.vault_backends.base.is_installed", lambda name: name == "bitwarden")
    monkeypatch.setattr("agent.vault_backends.unlock.lock", locked.append)
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    with pytest.raises(Exception, match="--ignore-user-config"):
        srv._methods["vault.source.set"](83, {"name": "bitwarden", "enabled": False})
    assert locked == []


def test_undetected_manager_stays_off(home, monkeypatch):
    monkeypatch.setattr("agent.vault_backends.base.is_installed", lambda name: False)
    rows = _sources_rows(home)
    assert rows["bitwarden"]["installed"] is False


def test_source_set_tolerates_scalar_vault_section(home, monkeypatch):
    """A hand-edited ``vault: true`` in config.yaml must not crash the Desktop
    Credential Vault source toggle: the malformed section is coerced to a dict
    before the opt-out is written (same YAML-shape hazard class _voice_cfg_dict
    documents for voice.*, #19835)."""
    monkeypatch.setattr(
        "agent.vault_backends.base.is_installed", lambda name: name == "bitwarden"
    )
    (home / "config.yaml").write_text("vault: true\n")
    _result(
        srv._methods["vault.source.set"](82, {"name": "bitwarden", "enabled": False})
    )
    rows = _sources_rows(home)
    assert rows["bitwarden"]["enabled"] is False


def test_remove_is_idempotent(home):
    item_id = _result(srv._methods["vault.add"](1, dict(_LOGIN_PARAMS)))["id"]
    assert _result(srv._methods["vault.remove"](2, {"id": item_id}))["removed"] is True
    assert _result(srv._methods["vault.remove"](3, {"id": item_id}))["removed"] is False
    assert _result(srv._methods["vault.list"](4, {}))["items"] == []


def test_remove_requires_id(home):
    err = _error(srv._methods["vault.remove"](1, {}))
    assert err["code"] == 5095


def _secret_of(item_id):
    from agent.vault_store import get_vault_store

    return get_vault_store().resolve_secret(item_id)


def test_update_edits_metadata_and_keeps_a_blank_password(home):
    """Settings -> Saved credentials -> Edit: label/origin/identifier change; a password left blank
    (omitted from ``secret``) keeps the stored one; id and created_at never move."""
    item_id = _result(srv._methods["vault.add"](1, dict(_LOGIN_PARAMS)))["id"]
    before = _result(srv._methods["vault.list"](2, {}))["items"][0]

    out = _result(
        srv._methods["vault.update"](
            3,
            {
                "id": item_id,
                "label": "Renamed login",
                "origin": "https://login.example.com/path",
                "secret": {"identifier_type": "username", "identifier": "renamed"},
            },
        )
    )
    assert out == {"id": item_id}

    after = _result(srv._methods["vault.list"](4, {}))["items"]
    assert len(after) == 1
    item = after[0]
    assert item["id"] == item_id
    assert item["created_at"] == before["created_at"]
    assert item["revision"] > before["revision"]
    assert item["label"] == "Renamed login"
    assert item["origin"] == "https://login.example.com"
    assert item["identifier"] == "renamed"
    assert item["identifier_type"] == "username"
    assert _secret_of(item_id) == {"password": "s3cret-pw-9000"}


def test_stale_rename_preserves_newer_login_binding(home):
    item_id = _result(srv._methods["vault.add"](1, dict(_LOGIN_PARAMS)))["id"]
    draft = _result(srv._methods["vault.list"](2, {}))["items"][0]
    identifier = {key: draft[key] for key in ("identifier_type", "identifier")}
    common = {"id": item_id, "expected_revision": draft["revision"]}
    new_origin = "https://other.example.com"
    first = {**common, "origin": new_origin, "secret": {**identifier, "password": "replacement"}}
    _result(srv._methods["vault.update"](3, first))
    saved = _result(srv._methods["vault.list"](4, {}))["items"][0]
    assert saved["revision"] > draft["revision"]
    assert saved["origin"] == new_origin

    # The other Edit dialog submits its prefilled metadata but leaves password blank.
    rename = {**common, "origin": draft["origin"], "label": "Renamed", "secret": identifier}
    err = _error(srv._methods["vault.update"](5, rename))
    assert err["code"] == 5195
    assert _result(srv._methods["vault.list"](6, {}))["items"] == [saved]
    assert _secret_of(item_id)["password"] == "replacement"

    fresh = {"id": item_id, "expected_revision": saved["revision"], "label": "Renamed"}
    _result(srv._methods["vault.update"](7, fresh))
    renamed = _result(srv._methods["vault.list"](8, {}))["items"][0]
    assert renamed["label"] == "Renamed"
    assert renamed["revision"] > saved["revision"]


def test_update_replaces_password_and_otp_without_echoing_them(home):
    item_id = _result(srv._methods["vault.add"](1, dict(_LOGIN_PARAMS)))["id"]
    out = srv._methods["vault.update"](
        2, {"id": item_id, "secret": {"password": "n3w-pw-4242", "otp_secret": "JBSWY3DPEHPK3PXP"}}
    )
    assert "n3w-pw-4242" not in json.dumps(out)
    assert "JBSWY3DPEHPK3PXP" not in json.dumps(out)
    _result(out)
    assert _secret_of(item_id) == {"password": "n3w-pw-4242", "otp_secret": "JBSWY3DPEHPK3PXP"}
    listed = _result(srv._methods["vault.list"](3, {}))["items"][0]
    assert listed["has_otp"] is True
    assert listed["label"] == "Example login"  # untouched metadata stays


def test_update_keeps_a_non_default_totp_on_a_metadata_only_edit(home):
    """A stored ``seed|digits|period|algo`` authenticator survives re-validation on edit."""
    params = dict(_LOGIN_PARAMS)
    params["secret"] = {
        "identifier_type": "email",
        "identifier": "user@example.com",
        "password": "s3cret-pw-9000",
        "otp_secret": "otpauth://totp/Ex:me?secret=JBSWY3DPEHPK3PXP&digits=8&period=60&algorithm=SHA256",
    }
    item_id = _result(srv._methods["vault.add"](1, params))["id"]
    stored = _secret_of(item_id)["otp_secret"]
    assert stored == "JBSWY3DPEHPK3PXP|8|60|SHA256"

    _result(srv._methods["vault.update"](2, {"id": item_id, "label": "Renamed login"}))

    assert _secret_of(item_id)["otp_secret"] == stored
    listed = _result(srv._methods["vault.list"](3, {}))["items"][0]
    assert listed["label"] == "Renamed login"
    assert listed["has_otp"] is True


def test_normalize_otp_secret_is_idempotent_and_strict_on_its_canonical_form():
    from agent.vault_store import VaultError, normalize_otp_secret

    canonical = "JBSWY3DPEHPK3PXP|8|60|SHA256"
    assert normalize_otp_secret(canonical) == canonical
    assert normalize_otp_secret("JBSWY3DPEHPK3PXP|6|30|SHA1") == "JBSWY3DPEHPK3PXP"
    for bad in ("JBSWY3DPEHPK3PXP|9|30|SHA1", "JBSWY3DPEHPK3PXP|6|0|SHA1", "JBSWY3DPEHPK3PXP|6|30|MD5",
                "JBSWY3DPEHPK3PX1|6|30|SHA1", "JBSWY3DPEHPK3PXP|6|30", "|6|30|SHA1"):
        with pytest.raises(VaultError):
            normalize_otp_secret(bad)


def test_update_merges_partial_payment_fields(home):
    item_id = _result(
        srv._methods["vault.add"](
            1,
            {
                "kind": "payment",
                "label": "Visa",
                "origin": "https://shop.example.com",
                "secret": {"card_number": "4111111111111111", "exp_month": "01", "exp_year": "2030",
                           "cvc": "123", "cardholder_name": "A Person"},
            },
        )
    )["id"]
    _result(srv._methods["vault.update"](2, {"id": item_id, "secret": {"exp_year": "2031", "cvc": "456"}}))
    assert _secret_of(item_id) == {"card_number": "4111111111111111", "exp_month": "01", "exp_year": "2031",
                                   "cvc": "456", "cardholder_name": "A Person"}


def test_update_validation_errors_are_clean_and_change_nothing(home):
    item_id = _result(srv._methods["vault.add"](1, dict(_LOGIN_PARAMS)))["id"]
    before = _result(srv._methods["vault.list"](2, {}))["items"]

    for rid, params in enumerate(
        [
            {},  # no id
            {"id": "vault_missing", "label": "x"},  # unknown id
            {"id": item_id, "label": "   "},  # blank label
            {"id": item_id, "origin": ""},  # a login needs an origin
            {"id": item_id, "origin": "not a url"},
            {"id": item_id, "secret": {"identifier": "", "password": "n3w-pw-4242"}},
            {"id": item_id, "secret": "n3w-pw-4242"},  # malformed payload
        ],
        start=10,
    ):
        err = _error(srv._methods["vault.update"](rid, params))
        assert err["code"] == 5095, params
        assert "n3w-pw-4242" not in json.dumps(err)
        assert "s3cret-pw-9000" not in json.dumps(err)

    assert _result(srv._methods["vault.list"](3, {}))["items"] == before
    assert _secret_of(item_id) == {"password": "s3cret-pw-9000"}


def test_launch_profile_vault_rpcs_stay_scoped_once_the_process_multiplexes(home, monkeypatch):
    """Once a second profile has been served, ``get_secret`` fails closed for unscoped reads. The
    launch profile's vault.* calls (Desktop sends no ``profile`` for it) must still bind the launch
    secret scope — otherwise every enabled manager's token read raises UnscopedSecretError and the
    Passwords & Logins panel shows "Could not load vault items" until the gateway restarts."""
    from agent.secret_scope import set_multiplex_active

    monkeypatch.setattr("agent.vault_backends.base.is_installed", lambda name: name == "onepassword")
    set_multiplex_active(True)  # conftest resets the latch per test
    assert _sources_rows(home)["onepassword"]["enabled"] is True
