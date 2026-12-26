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


def _archive_captcha_body(title: str = "archive.li", size: int = 59170) -> bytes:
    html = (
        f"<!doctype html><html><head><title>{title}</title></head><body>"
        "<div id='cf-wrapper'>"
        "<h1>archive.li</h1>"
        "<h2>One more step</h2>"
        "<p>Please complete the security check to access archive.li</p>"
        "<form id='challenge-form' class='challenge-form'>"
        "<div class='g-recaptcha'></div>"
        "</form>"
        "<p>Why do I have to complete a CAPTCHA? Completing the CAPTCHA proves you are a human.</p>"
        "</div></body></html>"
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
def test_validate_rejects_archive_mirror_captcha_interstitial(mirror_title):
    body = _archive_captcha_body(title=mirror_title)
    reason = recover_page.validate(body, "archive_today", "https://example.com/article")
    assert reason is not None


def test_validate_rejects_security_check_interstitial_with_generic_title():
    body = _archive_captcha_body(title="Security Verification")
    reason = recover_page.validate(body, "archive_today", "https://example.com/article")
    assert reason is not None


def test_validate_rejects_challenge_widget_unrelated_to_target_host():
    body = _pad(
        "<html><head><title>Check</title></head><body>"
        "<form id='challenge-form'><div class='h-captcha'></div></form>"
        "</body></html>"
    )
    reason = recover_page.validate(body, "archive_today", "https://example.com/article")
    assert reason is not None


def test_validate_accepts_real_archived_page():
    body = _real_archived_page()
    assert recover_page.validate(body, "archive_today", "https://example.com/article") is None
    assert recover_page.validate(body, "wayback", "https://example.com/article") is None


def test_validate_accepts_real_target_page_with_embedded_recaptcha_widget():
    body = _pad(
        "<html><head><title>Contact Example</title></head><body>"
        "<p>Welcome to example.com contact form.</p>"
        "<form><div class='g-recaptcha'></div></form>"
        "</body></html>"
    )
    assert recover_page.validate(body, "archive_today", "https://example.com/contact") is None


def test_archive_today_rotates_past_captcha_interstitial_to_working_mirror():
    captcha = _archive_captcha_body(title="archive.li")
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
    captcha = _archive_captcha_body(title="archive.li")

    with (
        patch.object(recover_page, "_fetch", return_value=(200, captcha)),
        patch.object(recover_page, "_fetch_follow", return_value=(429, b"rate limited", "https://web.archive.org/web/2/https://example.com")),
        patch.dict("os.environ", {}, clear=False),
    ):
        with patch.object(recover_page.os.environ, "get", return_value=None):
            assert recover_page.recover("https://example.com", timeout=10) is None
