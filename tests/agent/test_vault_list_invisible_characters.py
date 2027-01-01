"""Names in every vault listing carry no text that a person cannot see or that reads in another order."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.vault_store import VaultItemMeta, VaultStore

HIDDEN = "".join(chr(0xE0000 + ord(c)) for c in "hidden words")
FLAG = "\U0001F3F4" + "".join(chr(0xE0000 + ord(c)) for c in "gbsct") + "\U000E007F"
FAKE_FLAG = f"\U0001F3F4{HIDDEN}\U000E007F"  # shaped like a flag, but no flag any font has
LABEL, SHOWN_LABEL = f"Git\u202eHub {FLAG}{FAKE_FLAG} {HIDDEN}\u2066", f"GitHub {FLAG}\U0001F3F4 "  # an edit form trims the end
SITE, SHOWN_SITE = f"https://corp\u202e{HIDDEN}.test", "https://corp.test"
OTHER, SHOWN_OTHER = f"https://login\u2066{HIDDEN}.test", "https://login.test"
IDENTIFIER, SHOWN_IDENTIFIER = f"jo\u202d\u00e3o{HIDDEN}@corp.test", "jo\u00e3o@corp.test"


@pytest.fixture
def store(tmp_path):
    s = VaultStore(tmp_path / "vault")
    s.add_item("login", LABEL, {"identifier_type": "email", "identifier": IDENTIFIER, "password": "pw"},
               origin=SITE)
    return s


@pytest.fixture
def manager_item(store):
    """The same login as a password manager lists it: bound to two sites."""
    return replace(store.list_items()[0], allowed_origins=(SITE, OTHER))


def _backend(items):
    return SimpleNamespace(name="local", display_name="Hermes vault", needs_unlock=False,
                           is_unlocked=lambda: True, list_items=lambda: items)


def test_agent_listing(manager_item):
    from tools.browser_vault_tool import browser_vault_list

    with patch("agent.vault_backends.enabled_backends", return_value=[_backend([manager_item])]):
        item = json.loads(browser_vault_list())["items"][0]
    assert (item["label"], item["identifier"], item["handle"]) == (SHOWN_LABEL, SHOWN_IDENTIFIER, manager_item.id)
    assert (item["origin"], item["allowed_origins"]) == (SHOWN_SITE, [SHOWN_SITE, SHOWN_OTHER])


def test_client_listing_leaves_the_stored_entry_alone(manager_item):
    shown = manager_item.to_dict()
    assert (shown["label"], shown["identifier"], shown["id"]) == (SHOWN_LABEL, SHOWN_IDENTIFIER, manager_item.id)
    assert (shown["origin"], shown["allowed_origins"]) == (SHOWN_SITE, [SHOWN_SITE, SHOWN_OTHER])
    assert (manager_item.label, manager_item.identifier) == (LABEL, IDENTIFIER)  # what a fill types
    assert (manager_item.origin, manager_item.allowed_origins) == (SITE, (SITE, OTHER))  # what a fill matches


def _edit(store, **changed):
    """Save the Desktop's edit form: every field it was given goes back, the changed ones with a new value."""
    import tui_gateway.server as srv

    with patch("agent.vault_backends.enabled_backends", return_value=[_backend(store.list_items())]), \
         patch("agent.vault_store.get_vault_store", return_value=store):
        form = {**srv._methods["vault.list"](1, {})["result"]["items"][0], **changed}
        reply = srv._methods["vault.update"](2, {
            "id": form["id"], "expected_revision": form["revision"], "label": form["label"].strip(),
            "origin": form["origin"].strip(),
            "secret": {"identifier_type": form["identifier_type"], "identifier": form["identifier"].strip()}})
    assert reply["result"] == {"id": form["id"]}
    meta = store.list_items()[0]
    return meta.label, meta.identifier, meta.origin


@pytest.mark.parametrize("changed, saved", [
    ({"label": "Work"}, ("Work", IDENTIFIER, SITE)),
    ({"identifier": "ana@corp.test"}, (LABEL, "ana@corp.test", SITE)),
    ({"origin": "https://new.test"}, (LABEL, IDENTIFIER, "https://new.test")),
])
def test_editing_one_field_keeps_the_others_as_saved(store, changed, saved):
    assert _edit(store, **changed) == saved


def test_refusal_on_another_site(manager_item):
    from tools import browser_vault_tool as tool

    page = tool._CheckedPage("https://other.test", "S1")
    with patch.object(tool, "_focus_bound_origin", return_value=page) as focus:
        refusal = tool._bound_page_origin("task", manager_item, "login")
    assert refusal["error_type"] == "origin_mismatch" and f"({SHOWN_SITE}, {SHOWN_OTHER})" in refusal["error"]
    assert focus.call_args.args[1] == (SITE, OTHER)  # matching still uses the saved origins


def test_username_left_to_type_says_when_the_listing_differs(store):
    from tools.browser_vault_tool import _login_next

    meta = store.list_items()[0]
    assert "invisible characters" in _login_next(meta, identifier_filled=False)
    assert "invisible characters" not in _login_next(meta, identifier_filled=True)
    assert "invisible characters" not in _login_next(replace(meta, identifier="jo@corp.test"), identifier_filled=False)


def test_cli_table(store, capsys, monkeypatch):
    from hermes_cli import vault

    monkeypatch.setenv("COLUMNS", "300")
    with patch("agent.vault_backends.enabled_backends", return_value=[_backend(store.list_items())]):
        vault._cmd_list(SimpleNamespace())
    out = capsys.readouterr().out
    assert "GitHub" in out and SHOWN_IDENTIFIER in out and SHOWN_SITE in out
    assert not set(out) & {"\u202e", "\u202d", "\u2066"} and HIDDEN not in out


def test_payment_question(store):
    from tools import browser_vault_tool

    with patch("approval.prompt.request_elicitation_consent", return_value="decline") as ask:
        browser_vault_tool._confirm_payment_fill(LABEL, "https://shop.test")
    assert f"'{SHOWN_LABEL}'" in ask.call_args.args[0]


def test_item_without_an_identifier_keeps_its_shape():
    shown = VaultItemMeta(id="x", kind="payment", label="Visa", origin=None, created_at="now").to_dict()
    assert shown == {"id": "x", "kind": "payment", "label": "Visa", "origin": None, "created_at": "now"}
