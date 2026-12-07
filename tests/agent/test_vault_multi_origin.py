"""A local vault item may bind several origins, and every one of them is
matched exactly at fill time.

Contracts that must never regress:
1. ``add_item`` accepts one origin or a list; the first is primary and
   ``allowed_origins`` carries the whole de-duplicated set.
2. ``saved_origins`` (the fill matcher) accepts every listed origin and
   nothing else — no wildcard, subdomain, or path inference is ever derived.
3. Single-origin callers and pre-existing records without the
   ``allowed_origins`` key keep working unchanged.
4. Login items still require an origin and still expose exactly one.
"""

import pytest

from agent.vault_store import VaultError, VaultItemMeta, VaultStore, normalize_origins
from tools.browser_vault_context import saved_origins

_CARD = {
    "card_number": "4111111111111111",
    "cardholder_name": "Test Holder",
    "exp_month": "12",
    "exp_year": "2030",
    "cvc": "123",
}


def _store(tmp_path) -> VaultStore:
    return VaultStore(tmp_path / "vault")


def test_payment_item_binds_every_listed_origin(tmp_path):
    store = _store(tmp_path)
    meta = store.add_item(
        "payment", "multi", dict(_CARD),
        origin=["https://www.target.com", "https://www.walmart.com"],
    )
    assert meta.origin == "https://www.target.com"
    stored = store.get_meta(meta.id)
    assert set(saved_origins(stored)) == {"https://www.target.com", "https://www.walmart.com"}


def test_unlisted_and_inferred_origins_are_never_allowed(tmp_path):
    store = _store(tmp_path)
    meta = store.add_item("payment", "one", dict(_CARD), origin=["https://www.target.com"])
    allowed = saved_origins(store.get_meta(meta.id))
    assert "https://evil.example" not in allowed
    assert "https://target.com" not in allowed  # no subdomain inference


def test_duplicates_and_default_ports_collapse(tmp_path):
    assert normalize_origins(["https://a.example:443", "https://a.example", "https://b.example"]) == (
        "https://a.example",
        "https://b.example",
    )


def test_single_origin_callers_unchanged(tmp_path):
    store = _store(tmp_path)
    meta = store.add_item("payment", "single", dict(_CARD), origin="https://only.example")
    assert saved_origins(store.get_meta(meta.id)) == ["https://only.example"]


def test_record_without_allowed_origins_falls_back_to_origin():
    meta = VaultItemMeta(
        id="vault_old", kind="payment", label="old",
        origin="https://legacy.example", created_at="2020-01-01T00:00:00+00:00",
    )
    assert saved_origins(meta) == ["https://legacy.example"]


def test_schemeless_origin_is_rejected(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(VaultError):
        store.add_item("payment", "bad", dict(_CARD), origin=["nope"])


def test_login_items_still_require_an_origin(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(VaultError):
        store.add_item("login", "l", {
            "identifier_type": "email", "identifier": "a@b.c", "password": "x",
        })


def test_add_origin_attaches_a_new_store(tmp_path):
    store = _store(tmp_path)
    meta = store.add_item("payment", "one", dict(_CARD), origin=["https://www.target.com"])
    updated = store.add_origin(meta.id, "https://oneoff.example")
    assert set(saved_origins(store.get_meta(meta.id))) == {
        "https://www.target.com", "https://oneoff.example",
    }
    assert updated is not None and updated.origin == "https://www.target.com"  # primary unchanged


def test_add_origin_is_idempotent(tmp_path):
    store = _store(tmp_path)
    meta = store.add_item("payment", "one", dict(_CARD), origin=["https://www.target.com"])
    store.add_origin(meta.id, "https://oneoff.example")
    store.add_origin(meta.id, "https://oneoff.example")
    assert saved_origins(store.get_meta(meta.id)) == [
        "https://www.target.com", "https://oneoff.example",
    ]


def test_add_origin_never_widens_matching(tmp_path):
    store = _store(tmp_path)
    meta = store.add_item("payment", "one", dict(_CARD), origin=["https://www.target.com"])
    store.add_origin(meta.id, "https://oneoff.example")
    allowed = saved_origins(store.get_meta(meta.id))
    assert "https://oneoff.example" in allowed
    assert "https://example" not in allowed and "https://www.oneoff.example" not in allowed


def test_add_origin_refuses_login_items(tmp_path):
    store = _store(tmp_path)
    meta = store.add_item("login", "l", {
        "identifier_type": "email", "identifier": "a@b.c", "password": "x",
    }, origin="https://a.example")
    with pytest.raises(VaultError):
        store.add_origin(meta.id, "https://b.example")


def test_add_origin_rejects_malformed_and_unknown(tmp_path):
    store = _store(tmp_path)
    meta = store.add_item("payment", "one", dict(_CARD), origin=["https://www.target.com"])
    with pytest.raises(VaultError):
        store.add_origin(meta.id, "nope")
    assert store.add_origin("vault_missing", "https://ok.example") is None

