"""Every secret-bearing browser_vault fill is bound to the item's saved origins.

One behaviour per fill path (password, one-time code, payment card, address, save-then-fill): on a page
whose origin is not one the item was saved for, the tool refuses BEFORE the backend resolves any secret
value and before anything is written into the page; on a saved origin the fill goes ahead and the
in-page write is pinned to that origin.

The page is a stand-in for the CDP supervisor (current URL + inspected controls; it records every
secret-bearing evaluation). Secrets are dummy values in a temporary local vault.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from agent.vault_backends.local import LocalLoginBackend
from agent.vault_store import VaultStore, normalize_origin, totp_now

_PASSWORD = "dummy-password-7"
_OTP_SEED = "JBSWY3DPEHPK3PXP"  # base32 test seed, not a real account
_CARD = {"card_number": "4111111111111111", "cardholder_name": "Test User", "exp_month": "07",
         "exp_year": "2029", "cvc": "123", "billing_postal_code": "94107"}
_ADDRESS = {"address_line1": "1 Test Way", "city": "Testville", "state": "CA", "postal_code": "94107",
            "country": "US"}

_LOGIN_CONTROLS = [
    {"autocomplete": "username", "formIndex": 0, "index": 0, "label": "", "name": "user", "type": "text"},
    {"autocomplete": "current-password", "formIndex": 0, "index": 1, "label": "", "name": "pw", "type": "password"},
]
_OTP_CONTROLS = [{"autocomplete": "one-time-code", "formIndex": 0, "index": 0, "label": "Authentication code",
                  "name": "otp", "type": "text"}]
_CARD_CONTROLS = [
    {"autocomplete": "cc-number", "index": 0, "type": "text"},
    {"autocomplete": "cc-exp", "index": 1, "type": "text"},
    {"autocomplete": "cc-csc", "index": 2, "type": "text"},
]
_ADDRESS_CONTROLS = [
    {"autocomplete": "address-line1", "index": 0, "type": "text"},
    {"autocomplete": "postal-code", "index": 1, "type": "text"},
]


class _FakePage:
    """The supervisor's view of one open tab: answers origin reads and input inspection, and records every
    secret-bearing fill script as a write."""

    def __init__(self, href: str, controls: list[dict]):
        self.href, self.controls, self.writes = href, controls, []

    def focus_page(self, origin: str, accept=None) -> dict:
        return {"ok": bool(origin) and normalize_origin(self.href) == origin, "url": self.href, "session_id": "S1"}

    def current_page_session(self) -> str:
        return "S1"

    def evaluate_runtime(self, expression: str, *, session_id=None, **kwargs) -> dict:
        if expression.strip() == "window.location.href":
            return {"ok": True, "result": self.href}
        if "let filled = 0" in expression:  # the fill script (build_fill_js)
            self.writes.append(expression)
            return {"ok": True, "result": json.dumps({"filled": 1})}
        if '"landed"' in expression:  # the read-back (build_fill_verify_js): the page kept the value
            return {"ok": True, "result": json.dumps({"landed": 1, "reverted": 0, "missing": []})}
        return {"ok": True, "result": json.dumps(self.controls)}  # input inspection


class _RecordingBackend(LocalLoginBackend):
    """The real local backend, recording which secret kinds were resolved."""

    def __init__(self):
        self.resolved: list[str] = []

    def resolve_password(self, handle):
        self.resolved.append("password")
        return super().resolve_password(handle)

    def resolve_otp(self, handle):
        self.resolved.append("otp")
        return super().resolve_otp(handle)

    def resolve_secret(self, handle):
        self.resolved.append("secret")
        return super().resolve_secret(handle)


@pytest.fixture()
def vault(tmp_path):
    from agent import redact
    from agent.vault_backends import unlock as unlock_mod

    store = VaultStore(base_dir=tmp_path / "vault")
    backend = _RecordingBackend()
    asked: list[str] = []
    unlock_mod.set_code_prompt_callback(lambda site, hint: asked.append(site) or "000000")
    try:
        with patch("agent.vault_store.get_vault_store", return_value=store), \
             patch("agent.vault_backends.backend_for_handle", return_value=backend), \
             patch("agent.vault_backends.unlock.can_prompt_here", return_value=True):
            yield store, backend, asked
    finally:
        unlock_mod.set_code_prompt_callback(None)
        unlock_mod.set_save_login_prompt_callback(None)
        redact.clear_vault_redaction_values()


def _on_page(page: _FakePage):
    from tools import browser_vault_tool

    return patch.object(browser_vault_tool, "_ensure_supervisor", return_value=page)


def _login(store, origin="https://bank.example", otp=True):
    secret = {"identifier_type": "username", "identifier": "tester", "password": _PASSWORD}
    if otp:
        secret["otp_secret"] = _OTP_SEED
    return store.add_item("login", "Bank", secret, origin=origin)


def _refused_before_resolution(out: dict, backend: _RecordingBackend, page: _FakePage):
    assert out["success"] is False
    assert out["error_type"] == "origin_mismatch"
    assert backend.resolved == []
    assert page.writes == []


class TestOneTimeCode:
    def test_saved_code_is_not_minted_for_a_page_on_another_origin(self, vault):
        from tools import browser_vault_tool

        store, backend, asked = vault
        meta = _login(store)
        page = _FakePage("https://elsewhere.example/verify", _OTP_CONTROLS)
        with _on_page(page):
            out = json.loads(browser_vault_tool.browser_vault_enter_code(meta.id, task_id="t"))
        _refused_before_resolution(out, backend, page)
        assert asked == []  # a refusal, not a silent switch to asking the user

    def test_saved_code_is_minted_on_the_saved_origin_and_pinned_to_it(self, vault):
        from tools import browser_vault_tool

        store, backend, asked = vault
        meta = _login(store)
        page = _FakePage("https://bank.example/2fa", _OTP_CONTROLS)
        with _on_page(page):
            out = json.loads(browser_vault_tool.browser_vault_enter_code(meta.id, task_id="t"))
        assert out["success"] is True and out["source"] == "local" and out["origin"] == "https://bank.example"
        assert backend.resolved == ["otp"] and asked == []
        [write] = page.writes
        assert '"https://bank.example"' in write  # the in-page origin assert names the saved origin

    def test_a_code_without_a_saved_item_is_still_asked_of_the_user(self, vault):
        from tools import browser_vault_tool

        _, backend, asked = vault
        page = _FakePage("https://elsewhere.example/verify", _OTP_CONTROLS)
        with _on_page(page):
            out = json.loads(browser_vault_tool.browser_vault_enter_code(task_id="t"))
        assert out["success"] is True and out["source"] == "user"
        assert asked == ["elsewhere.example"] and backend.resolved == []


class TestFill:
    def test_password_is_not_resolved_for_a_page_on_another_origin(self, vault):
        from tools import browser_vault_tool

        store, backend, _ = vault
        meta = _login(store, otp=False)
        page = _FakePage("https://elsewhere.example/login", _LOGIN_CONTROLS)
        with _on_page(page):
            out = json.loads(browser_vault_tool.browser_vault_fill(meta.id, task_id="t"))
        _refused_before_resolution(out, backend, page)

    def test_card_is_refused_before_the_user_is_asked_to_confirm(self, vault):
        from tools import browser_vault_tool

        store, backend, _ = vault
        meta = store.add_item(kind="payment", label="Card", origin="https://shop.example", secret=_CARD)
        page = _FakePage("https://elsewhere.example/checkout", _CARD_CONTROLS)
        with _on_page(page), \
             patch("approval.prompt.request_elicitation_consent", return_value="accept") as consent:
            out = json.loads(browser_vault_tool.browser_vault_fill(meta.id, task_id="t"))
        _refused_before_resolution(out, backend, page)
        consent.assert_not_called()

    def test_address_is_not_resolved_for_a_page_on_another_origin(self, vault):
        from tools import browser_vault_tool

        store, backend, _ = vault
        meta = store.add_item(kind="address", label="Home", origin="https://shop.example", secret=_ADDRESS)
        page = _FakePage("https://elsewhere.example/shipping", _ADDRESS_CONTROLS)
        with _on_page(page):
            out = json.loads(browser_vault_tool.browser_vault_fill(meta.id, task_id="t"))
        _refused_before_resolution(out, backend, page)

    def test_save_login_fill_is_refused_when_the_page_left_the_saved_origin(self, vault):
        """save_login stores the login for the page it read, then fills through the same guard: a page that
        navigated away while the user was typing gets nothing."""
        from agent.vault_backends import unlock as unlock_mod
        from tools import browser_vault_tool

        store, backend, _ = vault
        page = _FakePage("https://bank.example/login", _LOGIN_CONTROLS)

        def prompt(origin, host):
            page.href = "https://elsewhere.example/login"
            return {"identifier": "tester", "password": _PASSWORD}

        unlock_mod.set_save_login_prompt_callback(prompt)
        with _on_page(page):
            out = json.loads(browser_vault_tool.browser_vault_save_login(task_id="t"))
        assert [m.origin for m in store.list_items()] == ["https://bank.example"]
        _refused_before_resolution(out["fill"], backend, page)


class _UnboundSupervisor(_FakePage):
    """A supervisor that is attached but holds no page it can read (Lightpanda's single page)."""

    def __init__(self):
        super().__init__("", [])

    def focus_page(self, origin, accept=None) -> dict:
        return {"ok": False, "error": "no open page"}

    def evaluate_runtime(self, expression: str, *, session_id=None, **kwargs) -> dict:
        return {"ok": False, "error": "supervisor has no attached page session"}


@pytest.mark.parametrize(("session", "supervisor", "error_type"), [
    ({"session_name": "bu-direct", "features": {}}, None, "supervisor_required"),  # a session with no CDP endpoint
    ({"features": {"local": True, "lightpanda": True}}, _UnboundSupervisor(), "engine_unsupported"),
])
def test_a_browser_the_vault_cannot_read_is_named_instead_of_asking_for_the_open_page(vault, session, supervisor,
                                                                                      error_type):
    """#132492, #157904: the login page is open, but the vault cannot reach or read the browser; the refusal
    names that, not "navigate to the login page first", and nothing is resolved."""
    from tools import browser_vault_tool

    store, backend, _ = vault
    meta = _login(store, otp=False)
    with patch("browser.session.session_for_task", return_value=session), \
            patch.object(browser_vault_tool, "_ensure_supervisor", return_value=supervisor):
        filled = json.loads(browser_vault_tool.browser_vault_fill(meta.id, task_id="t"))
        saved = json.loads(browser_vault_tool.browser_vault_save_login(task_id="t"))
    assert (filled["success"], filled["error_type"]) == (False, error_type)
    assert (saved["success"], saved["error_type"]) == (False, error_type)
    assert backend.resolved == []


def test_with_no_browser_open_yet_the_vault_asks_for_the_login_page(vault):
    """No browser session at all is not a browser the vault cannot reach: fill, save_login and enter_code
    ask for the page to be opened (browser_exec starts the browser), and nothing is resolved."""
    from tools import browser_vault_tool

    store, backend, _ = vault
    meta = _login(store, otp=False)
    with patch("browser.session.session_for_task", return_value={}), \
            patch.object(browser_vault_tool, "_ensure_supervisor", return_value=None):
        outs = [json.loads(op()) for op in (lambda: browser_vault_tool.browser_vault_fill(meta.id, task_id="t"),
                                            lambda: browser_vault_tool.browser_vault_save_login(task_id="t"),
                                            lambda: browser_vault_tool.browser_vault_enter_code(task_id="t"))]
    assert [(o["success"], o.get("error_type")) for o in outs] == [(False, None)] * 3
    assert "Navigate to the login page first" in outs[0]["error"]
    assert backend.resolved == []


def test_a_login_saved_for_an_ipv6_literal_fills_on_that_page(vault):
    """#134207: the login saved as ``http://[FD00:0DB8::1]`` binds the origin the browser reports for the
    page (``http://[fd00:db8::1]``), so the fill writes instead of refusing every time."""
    from tools import browser_vault_tool

    store, backend, _ = vault
    meta = _login(store, origin="http://[FD00:0DB8::1]", otp=False)
    assert meta.origin == "http://[fd00:db8::1]"
    page = _FakePage("http://[fd00:db8::1]/login", _LOGIN_CONTROLS)
    with _on_page(page):
        out = json.loads(browser_vault_tool.browser_vault_fill(meta.id, task_id="t"))
    assert out.get("error_type") != "origin_mismatch", out
    assert backend.resolved == ["password"] and len(page.writes) == 1
    assert '"http://[fd00:db8::1]"' in page.writes[0]  # the in-page origin assert names the page's own origin


_SITE_B = "https://other-site.example"
_SITE_B_PASSWORD = "site-b-password-9"
_SITE_B_SEED = "GEZDGNBVGY3TQOJQ"  # base32 test seed, not a real account


def _move_to_site_b(store, item_id: str) -> None:
    store.update_item(item_id, origin=_SITE_B, secret={"password": _SITE_B_PASSWORD, "otp_secret": _SITE_B_SEED})


class _EditedMidFillPage(_FakePage):
    """Inspecting the page's inputs (inside the fill, before the password is resolved) is the moment the
    user saves an edit that moves the item to site B with a new password."""

    def __init__(self, href, controls, store, item_id):
        super().__init__(href, controls)
        self.store, self.item_id, self.edited = store, item_id, False

    def evaluate_runtime(self, expression: str, *, session_id=None, **kwargs) -> dict:
        if "let landed = 0" in expression:  # the read-back (build_fill_verify_js): the page kept the value
            return {"ok": True, "result": json.dumps({"landed": 1, "reverted": 0, "missing": []})}
        if not self.edited and "let filled = 0" not in expression \
                and expression.strip() != "window.location.href":
            self.edited = True
            _move_to_site_b(self.store, self.item_id)
        return super().evaluate_runtime(expression, session_id=session_id, **kwargs)


class TestLocalItemEditedMidFill:
    """``vault.update`` changes a local item's origin and secret under the same id. The local backend's
    ``fill_context`` takes one locked snapshot: the in-context origin re-check and every secret resolved come
    from it, so an edit that lands mid-fill either refuses the fill or leaves it on the pre-edit secret for
    the origin it checked. Never the new site's secret on the checked page."""

    def test_an_edit_landing_mid_fill_never_writes_the_new_sites_password(self, vault):
        from tools import browser_vault_tool

        store, backend, _ = vault
        meta = _login(store, otp=False)
        page = _EditedMidFillPage("https://bank.example/login", _LOGIN_CONTROLS, store, meta.id)
        with _on_page(page):
            out = json.loads(browser_vault_tool.browser_vault_fill(meta.id, task_id="t", with_identifier=False))
        assert page.edited and store.get_meta(meta.id).origin == _SITE_B
        assert all(_SITE_B_PASSWORD not in write for write in page.writes), out
        # The fill goes ahead on the snapshot it checked: site A's own password, on site A's page.
        assert out["success"] is True and backend.resolved == ["password"]
        [write] = page.writes
        assert _PASSWORD in write and '"https://bank.example"' in write

    def test_an_edit_before_the_fill_context_refuses_the_checked_origin(self, vault):
        from tools.browser_vault_context import snapshot_refusal

        store, backend, _ = vault
        meta = _login(store)
        checked = backend.get_meta(meta.id)  # the pre-check read, before fill_context is entered
        _move_to_site_b(store, meta.id)
        with backend.fill_context():
            refusal = snapshot_refusal(backend, meta.id, checked, "https://bank.example")
        assert refusal is not None and refusal["error_type"] == "origin_mismatch"

    def test_secrets_resolved_inside_the_fill_context_are_the_checked_snapshots(self, vault):
        from tools.browser_vault_context import snapshot_refusal

        store, backend, _ = vault
        meta = _login(store)
        with backend.fill_context():
            assert snapshot_refusal(backend, meta.id, meta, "https://bank.example") is None
            _move_to_site_b(store, meta.id)  # the edit is saved (the store lock is not held across the fill)
            assert backend.resolve_password(meta.id) == _PASSWORD
            assert backend.resolve_otp(meta.id) == totp_now(_OTP_SEED)
            assert backend.get_meta(meta.id).origin == "https://bank.example"
        assert backend.resolve_password(meta.id) == _SITE_B_PASSWORD  # the next fill sees the edit

    def test_enter_code_after_an_edit_mints_no_code_for_the_old_origin(self, vault):
        from tools import browser_vault_tool

        store, backend, asked = vault
        meta = _login(store)
        page = _FakePage("https://bank.example/2fa", _OTP_CONTROLS)
        original = backend.fill_context

        def edit_then_enter():
            _move_to_site_b(store, meta.id)  # saved between the origin pre-check and the fill context
            return original()

        backend.fill_context = edit_then_enter
        with _on_page(page):
            out = json.loads(browser_vault_tool.browser_vault_enter_code(meta.id, task_id="t"))
        assert out.get("error_type") == "origin_mismatch", out
        assert backend.resolved == [] and page.writes == [] and asked == []


class TestLoginSubdomains:
    """A login saved for a domain fills on its https subdomains (sign-in often lives on account./login.),
    while lookalikes, other schemes and non-login kinds stay refused."""

    @pytest.mark.parametrize("page_origin", ["https://account.hyundai.com", "https://a.b.hyundai.com"])
    def test_subdomains_of_a_saved_login_domain_match(self, page_origin):
        from tools.browser_vault_context import origin_allowed

        assert origin_allowed(page_origin, ["https://hyundai.com"], "login")
        assert origin_allowed(page_origin, ["https://hyundai.com"], "otp")

    @pytest.mark.parametrize("page_origin", [
        "https://evilhyundai.com", "https://hyundai.com.evil.com", "http://account.hyundai.com",
        "https://account.hyundai.com:8443", "https://hyundai.co.kr",
    ])
    def test_lookalikes_other_schemes_and_ports_are_refused(self, page_origin):
        from tools.browser_vault_context import origin_allowed

        assert not origin_allowed(page_origin, ["https://hyundai.com"], "login")

    def test_parent_of_a_saved_subdomain_is_refused(self):
        from tools.browser_vault_context import origin_allowed

        assert not origin_allowed("https://hyundai.com", ["https://account.hyundai.com"], "login")

    @pytest.mark.parametrize("saved", ["https://co.kr", "https://github.io", "https://com", "https://10.0.0.1",
                                       "http://hyundai.com"])
    def test_shared_suffixes_ips_and_http_saves_never_widen(self, saved):
        from tools.browser_vault_context import origin_allowed

        host = saved.split("://", 1)[1]
        assert not origin_allowed(f"https://x.{host}", [saved], "login")

    def test_manager_items_with_a_website_list_stay_exact(self):
        from tools.browser_vault_context import origin_allowed

        assert not origin_allowed("https://account.hyundai.com", ["https://hyundai.com"], "login", subdomains=False)

    @pytest.mark.parametrize("kind", ["payment", "address"])
    def test_cards_and_addresses_stay_exact(self, kind):
        from tools.browser_vault_context import origin_allowed

        assert not origin_allowed("https://pay.shop.example", ["https://shop.example"], kind)
        assert origin_allowed("https://shop.example", ["https://shop.example"], kind)

    def test_password_fills_on_a_subdomain_pinned_to_the_page_origin(self, vault):
        from tools import browser_vault_tool

        class _LandingPage(_FakePage):
            def evaluate_runtime(self, expression, *, session_id=None, **kwargs):
                if "let landed = 0" in expression:  # read-back: the page kept the value
                    return {"ok": True, "result": json.dumps({"landed": 1, "reverted": 0, "missing": []})}
                return super().evaluate_runtime(expression, session_id=session_id, **kwargs)

        store, backend, _ = vault
        meta = _login(store, origin="https://bank.example", otp=False)
        page = _LandingPage("https://login.bank.example/signin", _LOGIN_CONTROLS)
        with _on_page(page):
            out = json.loads(browser_vault_tool.browser_vault_fill(meta.id, task_id="t", with_identifier=False))
        assert out["success"] is True and out["origin"] == "https://login.bank.example"
        assert backend.resolved == ["password"]
        [write] = page.writes
        assert '"https://login.bank.example"' in write

    def test_password_is_not_resolved_on_a_lookalike(self, vault):
        from tools import browser_vault_tool

        store, backend, _ = vault
        meta = _login(store, origin="https://bank.example", otp=False)
        page = _FakePage("https://bank.example.evil.test/signin", _LOGIN_CONTROLS)
        with _on_page(page):
            out = json.loads(browser_vault_tool.browser_vault_fill(meta.id, task_id="t"))
        _refused_before_resolution(out, backend, page)
