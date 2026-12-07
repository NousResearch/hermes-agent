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


class _FakePage:
    def __init__(self, origin):
        self.origin = origin
        self.session = None
        self.page = None


def _patch_page(monkeypatch, module, origin):
    monkeypatch.setattr(module, "_focus_bound_origin", lambda *a, **k: None)
    monkeypatch.setattr(module, "_current_page_check", lambda *a, **k: _FakePage(origin))


def _point_at_store(monkeypatch, store):
    """The tool resolves the profile vault; tests must not write to the real one."""
    import agent.vault_store as vs

    monkeypatch.setattr(vs, "get_vault_store", lambda: store)


def test_fill_auto_attaches_an_unknown_store_on_one_approval(tmp_path, monkeypatch):
    import approval.prompt as approval_prompt
    import tools.browser_vault_tool as bvt

    store = _store(tmp_path)
    meta = store.add_item("payment", "citi", dict(_CARD), origin=["https://www.target.com"])
    _patch_page(monkeypatch, bvt, "https://oneoff.example")
    _point_at_store(monkeypatch, store)
    asked = []

    def fake_consent(*a, **kw):
        asked.append((a[0] if a else "", a[1] if len(a) > 1 else "", kw.get("surface")))
        return "accept"

    monkeypatch.setattr(approval_prompt, "request_elicitation_consent", fake_consent)
    page, approved = bvt._auto_attach_origin("t", meta, {"error_type": "origin_mismatch"})
    assert approved is True
    assert page.origin == "https://oneoff.example"
    assert len(asked) == 1 and asked[0][2] == "vault-payment"
    assert "oneoff.example" in (asked[0][0] or "")
    assert "https://oneoff.example" in saved_origins(store.get_meta(meta.id))


def test_fill_declined_never_attaches_the_origin(tmp_path, monkeypatch):
    import approval.prompt as approval_prompt
    import tools.browser_vault_tool as bvt

    store = _store(tmp_path)
    meta = store.add_item("payment", "citi", dict(_CARD), origin=["https://www.target.com"])
    _patch_page(monkeypatch, bvt, "https://sketchy.example")
    _point_at_store(monkeypatch, store)
    monkeypatch.setattr(approval_prompt, "request_elicitation_consent",
                        lambda *a, **k: "decline")
    refusal, approved = bvt._auto_attach_origin("t", meta, {"error_type": "origin_mismatch"})
    assert approved is False
    assert refusal["error_type"] == "payment_declined"
    assert "https://sketchy.example" not in saved_origins(store.get_meta(meta.id))


def test_known_store_needs_no_approval(tmp_path, monkeypatch):
    import tools.browser_vault_tool as bvt

    store = _store(tmp_path)
    meta = store.add_item("payment", "citi", dict(_CARD), origin=["https://www.target.com"])
    _patch_page(monkeypatch, bvt, "https://www.target.com")
    refusal, approved = bvt._auto_attach_origin("t", meta, {"error_type": "origin_mismatch"})
    assert (refusal, approved) == ({"error_type": "origin_mismatch"}, False)


def test_login_items_are_never_auto_attached(tmp_path, monkeypatch):
    import tools.browser_vault_tool as bvt

    store = _store(tmp_path)
    meta = store.add_item("login", "l", {
        "identifier_type": "email", "identifier": "a@b.c", "password": "x",
    }, origin="https://a.example")
    _patch_page(monkeypatch, bvt, "https://b.example")
    refusal, approved = bvt._auto_attach_origin("t", meta, {"error_type": "origin_mismatch"})
    assert (refusal, approved) == ({"error_type": "origin_mismatch"}, False)


