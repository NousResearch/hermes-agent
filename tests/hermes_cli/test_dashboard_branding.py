"""Operator branding (``branding.product_name``, ``branding.dashboard.stylesheet``) on the server-rendered pages (#137507)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from hermes_cli import branding
from hermes_cli.dashboard_auth import login_page

PASSWORD = SimpleNamespace(name="basic", display_name="Owner", supports_password=True, interactive_login=True)
TOKEN = SimpleNamespace(name="session-token", display_name="Session token", supports_password=False, interactive_login=False)


@pytest.fixture
def configured(monkeypatch):
    def use(settings):
        monkeypatch.setattr(branding, "_settings", lambda: settings)
    return use


def _providers(monkeypatch, session, interactive):
    monkeypatch.setattr(login_page, "list_session_providers", lambda: session)
    monkeypatch.setattr(login_page, "list_interactive_providers", lambda: interactive)


def test_unset_branding_leaves_every_page_as_it_was(monkeypatch, configured):
    _providers(monkeypatch, [PASSWORD], [PASSWORD])
    configured({})
    page = login_page.render_login_html(prefix="/hermes")
    assert "<title>Sign in — Hermes Agent</title>" in page and 'Nous<span class="dot"></span>Research' in page
    assert branding.brand_page(page, "/hermes") == page
    configured({"product_name": "  ", "dashboard": {"stylesheet": "https://evil.example/x.css"}})
    assert login_page.render_login_html(prefix="/hermes") == page


def test_the_sign_in_page_names_the_product_and_links_the_stylesheet_behind_the_prefix(monkeypatch, configured):
    _providers(monkeypatch, [PASSWORD], [PASSWORD])
    configured({"product_name": "Acme <Desk>", "dashboard": {"stylesheet": "/assets/acme.css"}})
    page = login_page.render_login_html(prefix="/hermes")
    assert "<title>Sign in — Acme &lt;Desk&gt;</title>" in page
    assert '<div class="brand">Acme &lt;Desk&gt;</div>' in page
    assert "continue to the Acme &lt;Desk&gt; dashboard." in page
    assert "Hermes Agent" not in page and "Nous<span" not in page
    assert '<link rel="stylesheet" href="/hermes/assets/acme.css">\n</head>' in page
    assert login_page.render_login_html().count('href="/assets/acme.css"') == 1


def test_every_notice_page_is_branded_and_the_provider_less_one_gets_the_prefix(monkeypatch, configured):
    configured({"product_name": "Acme", "dashboard": {"stylesheet": "/assets/acme.css"}})
    _providers(monkeypatch, [], [])
    empty = login_page.render_login_html(prefix="/hermes")
    assert "<title>Sign-in unavailable — Acme</title>" in empty and 'href="/hermes/assets/acme.css"' in empty
    chooser = login_page.render_native_provider_choice_html(
        providers=[], authorize_path="/hermes/auth/native/authorize", code_challenge="c", code_challenge_method="S256",
        redirect_uri="https://example.test/cb", state="s", prefix="/hermes")
    assert 'href="/hermes/assets/acme.css"' in chooser
    _providers(monkeypatch, [TOKEN], [])
    token = login_page.render_login_html(prefix="/hermes")
    assert "<title>Token-gated dashboard — Acme</title>" in token and 'href="/hermes/assets/acme.css"' in token
    assert "<title>Launch-link sign-in — Acme</title>" in login_page.render_private_launch_html()
    assert "<title>Return to the app — Acme</title>" in login_page.render_native_sign_in_done_html()


def test_the_dashboard_index_gets_the_product_name_and_stylesheet(configured):
    configured({"product_name": "Acme", "dashboard": {"stylesheet": "/assets/acme.css"}})
    index = '<head><title>Hermes Agent - Dashboard</title><link rel="stylesheet" href="/hermes/assets/index-x.css"></head>'
    assert branding.brand_page(index, "/hermes") == (
        '<head><title>Acme - Dashboard</title><link rel="stylesheet" href="/hermes/assets/index-x.css">'
        '<link rel="stylesheet" href="/hermes/assets/acme.css">\n</head>')


@pytest.mark.parametrize("sheet", ["", "assets/x.css", "//evil.example/x.css", "https://evil.example/x.css", 7])
def test_only_a_same_origin_path_is_linked(configured, sheet):
    configured({"dashboard": {"stylesheet": sheet}})
    assert branding.dashboard_stylesheet() == ""
