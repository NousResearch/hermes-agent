"""Regression tests for ignoring whitespace-only vault secrets (#170043)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from agent.redact_vault_values import (
    REDACTED_VAULT_VALUE,
    clear_vault_redaction_values,
    redact_registered_vault_values,
    register_vault_redaction_value,
    vault_scope,
    vault_values,
)
from agent.vault_store import VaultError, VaultStore


@pytest.fixture(autouse=True)
def _clean_vault_registry():
    clear_vault_redaction_values()
    yield
    clear_vault_redaction_values()


@pytest.mark.parametrize("blank_secret", [" ", "   ", "\t\n", "\r\n", "", None])
def test_register_vault_redaction_value_ignores_whitespace_only(blank_secret):
    register_vault_redaction_value(blank_secret)
    assert vault_values(vault_scope()) == ()
    sample = "hello world\tline two\n"
    assert redact_registered_vault_values(sample) == sample


def test_register_vault_redaction_value_still_redacts_non_whitespace_passwords():
    register_vault_redaction_value(" ")
    register_vault_redaction_value(" padded secret ")
    values = vault_values(vault_scope())
    assert " " not in values
    assert " padded secret " in values

    redacted = redact_registered_vault_values("token= padded secret  is ok")
    assert redacted == f"token={REDACTED_VAULT_VALUE} is ok"


@pytest.mark.parametrize("blank_password", [" ", "   ", "\t\n", ""])
def test_vault_store_rejects_whitespace_only_login_password(tmp_path, blank_password):
    store = VaultStore(base_dir=tmp_path / "vault")
    with pytest.raises(VaultError, match="login items require identifier and password"):
        store.add_item(
            "login",
            "acme",
            {"identifier_type": "email", "identifier": "a@acme.test", "password": blank_password},
            origin="https://acme.test",
        )


def test_vault_store_preserves_non_whitespace_password_with_spaces(tmp_path):
    store = VaultStore(base_dir=tmp_path / "vault")
    meta = store.add_item(
        "login",
        "acme",
        {"identifier_type": "email", "identifier": "a@acme.test", "password": " padded "},
        origin="https://acme.test",
    )
    assert store.resolve_secret(meta.id)["password"] == " padded "


def test_browser_vault_save_login_declines_whitespace_only_password(tmp_path, monkeypatch):
    from agent.vault_backends import unlock as unlock_mod
    from tools import browser_vault_tool

    store = VaultStore(base_dir=tmp_path / "vault")
    unlock_mod.set_save_login_prompt_callback(lambda origin, site: {"identifier": "a@acme.test", "password": " "})
    monkeypatch.setattr(browser_vault_tool, "_current_page_origin", lambda task_id: "https://acme.test")
    try:
        with patch("agent.vault_store.get_vault_store", return_value=store), \
             patch("agent.vault_backends.unlock.can_prompt_here", return_value=True):
            out = json.loads(browser_vault_tool.browser_vault_save_login(task_id="t1"))
    finally:
        unlock_mod.set_save_login_prompt_callback(None)

    assert out["success"] is False
    assert out["error_type"] == "save_declined"
    assert store.list_items() == []


def test_browser_vault_fill_skips_whitespace_password_and_redaction(monkeypatch):
    from types import SimpleNamespace
    from agent.vault_store import VaultItemMeta
    from tools import browser_vault_tool

    meta = VaultItemMeta(
        id="vault_123",
        kind="login",
        label="acme",
        origin="https://acme.test",
        created_at="2026-12-14T00:00:00Z",
        identifier_type="email",
        identifier="a@acme.test",
    )
    fake_backend = SimpleNamespace(
        name="local",
        display_name="Local Vault",
        needs_unlock=False,
        is_unlocked=lambda: True,
        get_meta=lambda handle: meta,
        resolve_password=lambda handle: " ",
    )

    monkeypatch.setattr(
        browser_vault_tool,
        "_eval_js",
        lambda task_id, js: {
            "success": True,
            "result": json.dumps([
                {
                    "index": 0,
                    "type": "password",
                    "name": "password",
                    "autocomplete": "current-password",
                    "label": "Password",
                    "formIndex": 0,
                }
            ]),
        },
    )

    out = json.loads(
        browser_vault_tool._fill_bound_page(
            fake_backend,
            "vault_123",
            meta,
            "https://acme.test",
            "t1",
            "nonce-1",
            with_identifier=False,
        )
    )

    assert out["success"] is False
    assert "No fillable login field matched" in out["error"]
    assert vault_values(vault_scope()) == ()
