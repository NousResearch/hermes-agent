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
from agent.vault_store import VaultStore, normalize_origin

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

    def focus_page(self, origin: str, *, accept=None, unique=False) -> dict:
        return {"ok": not origin or normalize_origin(self.href) == origin, "url": self.href, "session_id": "S1"}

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

    def focus_page(self, origin, *, accept=None, unique=False) -> dict:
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
        code = json.loads(browser_vault_tool.browser_vault_enter_code(meta.id, task_id="t"))
    assert (filled["success"], filled["error_type"]) == (False, error_type)
    assert (saved["success"], saved["error_type"]) == (False, error_type)
    assert (code["success"], code["error_type"]) == (False, error_type)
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
