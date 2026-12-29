"""Names in every vault listing carry no text that a person cannot see or that reads in another order."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.vault_store import VaultItemMeta, VaultStore

HIDDEN = "".join(chr(0xE0000 + ord(c)) for c in "hidden words")
FLAG = "\U0001F3F4" + "".join(chr(0xE0000 + ord(c)) for c in "gbsct") + "\U000E007F"
FAKE_FLAG = f"\U0001F3F4{HIDDEN}\U000E007F"  # shaped like a flag, but no flag any font has
LABEL, SHOWN_LABEL = f"Git\u202eHub {FLAG}{FAKE_FLAG}{HIDDEN}\u2066", f"GitHub {FLAG}\U0001F3F4"
IDENTIFIER, SHOWN_IDENTIFIER = f"jo\u202d\u00e3o{HIDDEN}@corp.test", "jo\u00e3o@corp.test"


@pytest.fixture
def store(tmp_path):
    s = VaultStore(tmp_path / "vault")
    s.add_item("login", LABEL, {"identifier_type": "email", "identifier": IDENTIFIER, "password": "pw"},
               origin="https://corp.test")
    return s


def _backend(items):
    return SimpleNamespace(name="local", display_name="Hermes vault", needs_unlock=False,
                           is_unlocked=lambda: True, list_items=lambda: items)


def test_agent_listing(store):
    from tools.browser_vault_tool import browser_vault_list

    meta = store.list_items()[0]
    with patch("agent.vault_backends.enabled_backends", return_value=[_backend([meta])]):
        item = json.loads(browser_vault_list())["items"][0]
    assert (item["label"], item["identifier"], item["handle"]) == (SHOWN_LABEL, SHOWN_IDENTIFIER, meta.id)


def test_client_listing_leaves_the_stored_entry_alone(store):
    meta = store.list_items()[0]
    shown = meta.to_dict()
    assert (shown["label"], shown["identifier"], shown["id"]) == (SHOWN_LABEL, SHOWN_IDENTIFIER, meta.id)
    assert (meta.label, meta.identifier) == (LABEL, IDENTIFIER)  # what a fill types


def test_cli_table(store, capsys, monkeypatch):
    from hermes_cli import vault

    monkeypatch.setenv("COLUMNS", "300")
    with patch("agent.vault_backends.enabled_backends", return_value=[_backend(store.list_items())]):
        vault._cmd_list(SimpleNamespace())
    out = capsys.readouterr().out
    assert "GitHub" in out and SHOWN_IDENTIFIER in out
    assert not set(out) & {"\u202e", "\u202d", "\u2066"} and HIDDEN not in out


def test_payment_question(store):
    from tools import browser_vault_tool

    with patch("approval.prompt.request_elicitation_consent", return_value="decline") as ask:
        browser_vault_tool._confirm_payment_fill(LABEL, "https://shop.test")
    assert f"'{SHOWN_LABEL}'" in ask.call_args.args[0]


def test_item_without_an_identifier_keeps_its_shape():
    shown = VaultItemMeta(id="x", kind="payment", label="Visa", origin=None, created_at="now").to_dict()
    assert shown == {"id": "x", "kind": "payment", "label": "Visa", "origin": None, "created_at": "now"}
