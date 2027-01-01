"""Behaviour tests for skills/web/blocked-page-recovery/scripts/recover_page.py.

Regression for #174075: archive.today / archive.li CAPTCHA interstitials
carry a generic mirror title (e.g. ``<title>archive.li</title>``) and a large
HTML body, so ``validate()`` must reject them instead of reporting
``recovered: true``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "skills"
    / "web"
    / "blocked-page-recovery"
    / "scripts"
    / "recover_page.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("recover_page", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


recover_page = _load_module()


def _pad(html: str, min_bytes: int = 4096) -> bytes:
    raw = html.encode("utf-8")
    if len(raw) >= min_bytes:
        return raw
    return raw + (b"\n<!-- " + b"x" * (min_bytes - len(raw)) + b" -->")


def _mirror_title_only_body(title: str = "archive.li", size: int = 59170) -> bytes:
    html = (
        f"<!doctype html><html><head><title>{title}</title></head><body>"
        "<div class='page'><p>Loading archived snapshot...</p></div>"
        "</body></html>"
    )
    return _pad(html, min_bytes=size)


def _boilerplate_only_body(title: str = "Checking Access", size: int = 4096) -> bytes:
    html = (
        f"<!doctype html><html><head><title>{title}</title></head><body>"
        "<div id='cf-wrapper'>"
        "<p>Please complete the security check to access this site.</p>"
        "<p>Why do I have to complete a CAPTCHA? Completing the CAPTCHA proves you are a human.</p>"
        "</div></body></html>"
    )
    return _pad(html, min_bytes=size)


def _security_check_title_only_body(title: str = "Security Check", size: int = 4096) -> bytes:
    html = (
        f"<!doctype html><html><head><title>{title}</title></head><body>"
        "<div id='cf-wrapper'>"
        "<p>Verifying your browser before continuing.</p>"
        "</div></body></html>"
    )
    return _pad(html, min_bytes=size)


def _challenge_form_widget_only_body(size: int = 4096) -> bytes:
    html = (
        "<!doctype html><html><head><title>Check</title></head><body>"
        "<form id='challenge-form'><div class='h-captcha'></div></form>"
        "</body></html>"
    )
    return _pad(html, min_bytes=size)


def _bare_standalone_widget_body(size: int = 4096) -> bytes:
    html = (
        "<!doctype html><html><head><title>Verify</title></head><body>"
        "<form action='/verify' method='post'>"
        "<div class='g-recaptcha'></div>"
        "<button type='submit'>Continue</button>"
        "</form></body></html>"
    )
    return _pad(html, min_bytes=size)


def _real_archived_page(host: str = "example.com", title: str = "Example Domain") -> bytes:
    html = (
        f"<!doctype html><html><head><title>{title}</title>"
        f"<link rel='canonical' href='https://{host}/article'></head><body>"
        "<main><h1>Example Domain</h1>"
        "<p>This domain is for use in illustrative examples in documents. "
        "We also discuss how CAPTCHA widgets work on modern websites.</p>"
        "</main></body></html>"
    )
    return _pad(html, min_bytes=4096)


@pytest.mark.parametrize("mirror_title", ["archive.li", "archive.ph", "archive.md", "archive.is", "archive.today"])
def test_validate_rejects_archive_mirror_title_only_interstitial(mirror_title):
    body = _mirror_title_only_body(title=mirror_title)
    reason = recover_page.validate(body, "archive_today", "https://example.com/article")
    assert reason == f"archive_mirror_interstitial:{mirror_title!r}"


def test_validate_rejects_boilerplate_only_interstitial():
    body = _boilerplate_only_body()
    reason = recover_page.validate(body, "archive_today", "https://example.com/article")
    assert reason is not None
    assert reason.startswith("interstitial_body:")


def test_validate_rejects_security_check_title_with_challenge_structure():
    body = _security_check_title_only_body(title="Security Check")
    reason = recover_page.validate(body, "archive_today", "https://example.com/article")
    assert reason == "interstitial_title:'security check'"


def test_validate_rejects_standalone_challenge_form_widget():
    body = _challenge_form_widget_only_body()
    reason = recover_page.validate(body, "archive_today", "https://example.com/article")
    assert reason == "captcha_interstitial"


def test_validate_rejects_bare_standalone_widget_interstitial():
    body = _bare_standalone_widget_body()
    reason = recover_page.validate(body, "archive_today", "https://example.com/article")
    assert reason == "captcha_interstitial"


def test_validate_accepts_real_archived_page():
    body = _real_archived_page()
    assert recover_page.validate(body, "archive_today", "https://example.com/article") is None
    assert recover_page.validate(body, "wayback", "https://example.com/article") is None


@pytest.mark.parametrize(
    "title",
    ["Security Checklist", "Production Security Checklist", "Cloud Security Check Guide"],
)
@pytest.mark.parametrize("route", ["archive_today", "wayback", "jina"])
def test_validate_accepts_legitimate_security_article_titles(title, route):
    body = _real_archived_page(title=title)
    assert recover_page.validate(body, route, "https://example.com/security-checklist") is None


@pytest.mark.parametrize("route", ["archive_today", "wayback", "jina"])
def test_validate_accepts_article_quoting_challenge_instructions(route):
    if route == "jina":
        body = (
            "# Fixing Cloudflare CAPTCHA Errors\n\n"
            'Users sometimes see "Please complete the security check to access" '
            'or "Enable JavaScript and cookies to continue" when browsing over a VPN. '
            "This troubleshooting guide explains why those warnings appear and how to "
            "diagnose proxy headers, clock skew, and blocked cookies without disabling "
            "browser privacy protections.\n" * 6
        ).encode("utf-8")
    else:
        body = _pad(
            "<!doctype html><html><head><title>Fixing Cloudflare CAPTCHA Errors</title></head>"
            "<body><article><h1>Troubleshooting Challenge Errors</h1>"
            "<p>Sometimes visitors encounter the message "
            '"Please complete the security check to access" or '
            '"Enable JavaScript and cookies to continue" when browsing behind a VPN.</p>'
            "<p>Here is how to verify proxy configuration and browser settings.</p>"
            "</article></body></html>"
        )
    assert recover_page.validate(body, route, "https://example.com/docs/cloudflare-errors") is None


def test_validate_accepts_real_target_page_with_embedded_recaptcha_widget():
    body = _pad(
        "<html><head><title>Contact Example</title></head><body>"
        "<p>Welcome to example.com contact form.</p>"
        "<form><div class='g-recaptcha'></div></form>"
        "</body></html>"
    )
    assert recover_page.validate(body, "archive_today", "https://example.com/contact") is None


@pytest.mark.parametrize("widget_class", ["g-recaptcha", "h-captcha", "cf-turnstile"])
def test_validate_accepts_relative_link_contact_page_with_embedded_widget_and_no_hostname(widget_class):
    body = _pad(
        "<!doctype html><html><head><title>Contact Us</title>"
        "<link rel='stylesheet' href='/assets/site.css'></head><body>"
        "<nav><a href='/'>Home</a> <a href='/about'>About</a> <a href='/contact'>Contact</a></nav>"
        "<main><h1>Contact Us</h1>"
        "<p>Send us a message using the form below and our team will respond promptly.</p>"
        "<form action='/contact/submit' method='post'>"
        "<label>Email <input type='email' name='email' required></label>"
        "<label>Message <textarea name='message'></textarea></label>"
        f"<div class='{widget_class}' data-sitekey='site-key-123'></div>"
        "<button type='submit'>Send Message</button>"
        "</form></main></body></html>"
    )
    assert b"example.com" not in body.lower()
    assert recover_page.validate(body, "archive_today", "https://example.com/contact") is None


def test_archive_today_rotates_past_captcha_interstitial_to_working_mirror():
    captcha = _mirror_title_only_body(title="archive.li")
    real = _real_archived_page()

    def fake_fetch(url: str, timeout: int, headers=None, retries_on_429: int = 2):
        if "archive.ph" in url:
            return 200, captcha
        if "archive.md" in url:
            return 200, real
        return 429, b""

    with patch.object(recover_page, "_fetch", side_effect=fake_fetch):
        result = recover_page.try_archive_today("https://example.com/article", timeout=10)

    assert result is not None
    assert result["route"] == "archive_today:archive.md"
    assert result["body"] == real


def test_recover_returns_none_when_wayback_429_and_all_archive_mirrors_serve_captcha():
    captcha = _mirror_title_only_body(title="archive.li")

    with (
        patch.object(recover_page, "_fetch", return_value=(200, captcha)),
        patch.object(recover_page, "_fetch_follow", return_value=(429, b"rate limited", "https://web.archive.org/web/2/https://example.com")),
        patch.dict("os.environ", {}, clear=False),
    ):
        with patch.object(recover_page.os.environ, "get", return_value=None):
            assert recover_page.recover("https://example.com", timeout=10) is None
