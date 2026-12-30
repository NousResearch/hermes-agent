"""Tests for ``hermes doctor --live`` — opt-in bounded real-call tool-backend probes.

All probes are mocked at the HTTP/client layer; no real network calls are made.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import ModuleType, SimpleNamespace
from urllib.parse import urlsplit

import pytest

from hermes_cli import doctor_live
from hermes_cli.config import get_config_path, load_config_readonly
from hermes_cli.doctor_live import (
    maybe_run_live_checks,
    run_live_checks,
)

# The exact environment Clash Verge / mihomo exports (issue #118159): a bracketed-IPv6
# NO_PROXY entry that httpx 0.28.1 cannot parse into a proxy mount.
_CLASH_NO_PROXY = "127.0.0.1,localhost,::1,[::1]"


@pytest.fixture
def clash_env(monkeypatch):
    for key in ("NO_PROXY", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_PROXY", _CLASH_NO_PROXY)
    monkeypatch.setenv("no_proxy", _CLASH_NO_PROXY)


class _Probes(BaseHTTPRequestHandler):
    """Minimal 200-origin for live-path tests; every request is a bare metadata GET."""

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):
        pass  # keep test output clean


def _args(live: bool = True) -> argparse.Namespace:
    return argparse.Namespace(live=live)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Strip backend credentials so each test opts in explicitly."""
    for var in ("FIRECRAWL_API_KEY", "FIRECRAWL_API_URL", "FAL_KEY", "OPENAI_API_KEY",
                "ELEVENLABS_API_KEY", "GROQ_API_KEY", "STT_OPENAI_BASE_URL", "GROQ_BASE_URL",
                "ELEVENLABS_STT_BASE_URL", "OPENAI_BASE_URL", "VOICE_TOOLS_OPENAI_KEY"):
        monkeypatch.delenv(var, raising=False)
    # Default: empty config, no MCP servers, local tts/stt.
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    # Default: browser not installed.
    monkeypatch.setattr(doctor_live, "_browser_available", lambda: False)


def _audio_result(monkeypatch, kind, provider, section) -> doctor_live.ProbeResult:
    """The *kind* check with a real config.yaml, which speech's own key lookup reads too."""
    get_config_path().write_text(json.dumps({kind: {"provider": provider, provider: section}}))
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", load_config_readonly)
    return {r.name: r for r in run_live_checks([])}[kind.upper()]


def _audio_status(monkeypatch, kind, provider, section) -> str:
    return _audio_result(monkeypatch, kind, provider, section).status


class TestLiveFlagGating:

    def test_no_live_flag_means_zero_probes(self, monkeypatch):
        called = []
        monkeypatch.setattr(
            doctor_live, "run_live_checks",
            lambda *a, **k: called.append(True))
        result = maybe_run_live_checks(_args(live=False), [])
        assert result is None
        assert called == []



    def test_live_check_crash_never_propagates(self, monkeypatch, capsys):
        def _boom(*a, **k):
            raise RuntimeError("probe subsystem exploded")

        monkeypatch.setattr(doctor_live, "run_live_checks", _boom)
        # Must not raise.
        maybe_run_live_checks(_args(live=True), [])


class TestConfiguredOnlySelection:
        # No issues appended for skips.

    def test_unconfigured_backends_do_not_touch_network(self, monkeypatch):
        def _no_net(*a, **k):
            raise AssertionError("HTTP call made for unconfigured backend")

        monkeypatch.setattr(doctor_live, "_http_get", _no_net)
        results = run_live_checks([])
        assert all(r.status == "skip" for r in results)

    def test_firecrawl_probed_when_key_present(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
        calls = []

        def _fake_get(url, headers=None, timeout=None):
            calls.append(url)
            return SimpleNamespace(status_code=200)

        monkeypatch.setattr(doctor_live, "_http_get", _fake_get)
        results = {r.name: r for r in run_live_checks([])}
        assert results["Firecrawl"].status == "pass"
        assert any("firecrawl" in u for u in calls)

    def test_firecrawl_invalid_key_fails_and_appends_issue(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-bad")
        monkeypatch.setattr(
            doctor_live, "_http_get",
            lambda *a, **k: SimpleNamespace(status_code=401))
        issues: list[str] = []
        results = {r.name: r for r in run_live_checks(issues)}
        assert results["Firecrawl"].status == "fail"
        assert any("FIRECRAWL" in i or "Firecrawl" in i for i in issues)

    def test_self_hosted_firecrawl_skips_cloud_credit_probe(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-local")
        monkeypatch.setenv("FIRECRAWL_API_URL", "http://127.0.0.1:3002")

        def _no_net(*a, **k):
            raise AssertionError("HTTP call made for self-hosted Firecrawl")

        monkeypatch.setattr(doctor_live, "_http_get", _no_net)
        issues: list[str] = []
        results = {r.name: r for r in run_live_checks(issues)}
        assert results["Firecrawl"].status == "skip"
        assert "self-hosted" in results["Firecrawl"].detail
        assert issues == []

    def test_firecrawl_cloud_url_is_still_probed(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
        monkeypatch.setenv("FIRECRAWL_API_URL", "https://api.firecrawl.dev/")
        monkeypatch.setattr(doctor_live, "_http_get", lambda *a, **k: SimpleNamespace(status_code=200))
        assert {r.name: r.status for r in run_live_checks([])}["Firecrawl"] == "pass"

    @pytest.mark.parametrize("kind, provider, key_env, url_env", [
        ("tts", "openai", "OPENAI_API_KEY", "OPENAI_BASE_URL"),
        ("tts", "elevenlabs", "ELEVENLABS_API_KEY", None),
        ("stt", "openai", "OPENAI_API_KEY", "STT_OPENAI_BASE_URL"),
        ("stt", "groq", "GROQ_API_KEY", "GROQ_BASE_URL"),
        ("stt", "elevenlabs", "ELEVENLABS_API_KEY", "ELEVENLABS_STT_BASE_URL"),
    ])
    def test_audio_key_of_a_self_hosted_server_is_not_sent_to_the_vendor(
            self, monkeypatch, kind, provider, key_env, url_env):
        monkeypatch.setenv(key_env, "tok-TEST")
        sent = []
        monkeypatch.setattr(doctor_live, "_http_get",
                            lambda url, **_: sent.append(url) or SimpleNamespace(status_code=200))

        def status(section):
            return _audio_status(monkeypatch, kind, provider, section)

        if provider != "groq":  # transcription ignores stt.groq.base_url
            assert status({"base_url": "http://127.0.0.1:8880/v1"}) == "skip"
        if url_env:
            monkeypatch.setenv(url_env, "http://127.0.0.1:8880/v1")
            assert status({}) == status({"base_url": "  "}) == "skip"
            monkeypatch.delenv(url_env)
        assert sent == []
        assert status({}) == "pass"
        assert len(sent) == 1

    @pytest.mark.parametrize("kind, provider, url_env", [
        ("tts", "openai", None), ("tts", "elevenlabs", None), ("stt", "openai", None),
        ("stt", "elevenlabs", None), ("stt", "groq", "GROQ_BASE_URL"),
    ])
    def test_self_hosted_speech_without_a_key_still_warns(self, monkeypatch, kind, provider, url_env):
        url = "https://speech.example.com/v1"
        if url_env:
            monkeypatch.setenv(url_env, url)
        assert _audio_status(monkeypatch, kind, provider, {} if url_env else {"base_url": url}) == "warn"

    def test_self_hosted_speech_key_is_found_where_speech_finds_it(self, monkeypatch):
        remote, local = "https://speech.example.com/v1", "http://127.0.0.1:8880/v1"
        # Transcription needs no key for a local OpenAI-compatible server; text-to-speech does.
        assert _audio_status(monkeypatch, "stt", "openai", {"base_url": local}) == "skip"
        assert _audio_status(monkeypatch, "tts", "openai", {"base_url": local}) == "warn"
        for kind in ("tts", "stt"):
            assert _audio_status(monkeypatch, kind, "openai", {"base_url": remote, "api_key": "tok-TEST"}) == "skip"
        monkeypatch.setenv("VOICE_TOOLS_OPENAI_KEY", "tok-TEST")
        for kind in ("tts", "stt"):
            assert _audio_status(monkeypatch, kind, "openai", {"base_url": remote}) == "skip"

    def test_openai_base_url_skip_says_it_covers_streamed_speech_only(self, monkeypatch):
        from speech.synthesis.openai_compatible import _resolve_openai_audio_client_config

        monkeypatch.setenv("OPENAI_API_KEY", "tok-TEST")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.com/v1")
        monkeypatch.setattr(doctor_live, "_http_get", lambda *a, **k: pytest.fail("vendor probed"))

        only_env = _audio_result(monkeypatch, "tts", "openai", {})
        assert only_env.status == "skip"
        assert "streamed speech only" in only_env.detail and "tts.openai.base_url" in only_env.detail
        # The host the message names is the one non-streamed speech really calls.
        assert urlsplit(_resolve_openai_audio_client_config()[1]).hostname in only_env.detail

        explicit = _audio_result(monkeypatch, "tts", "openai", {"base_url": "https://speech.example.com/v1"})
        monkeypatch.setenv("STT_OPENAI_BASE_URL", "https://speech.example.com/v1")
        stt = _audio_result(monkeypatch, "stt", "openai", {})
        for result in (explicit, stt):
            assert result.status == "skip" and "streamed" not in result.detail

    def test_groq_endpoint_is_the_one_transcription_uses(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "tok-TEST")
        monkeypatch.setattr(doctor_live, "_http_get", lambda *a, **k: SimpleNamespace(status_code=200))

        def status(base_url):
            monkeypatch.setattr("hermes_cli.config.load_config_readonly",
                                lambda: {"stt": {"provider": "groq", "groq": {"base_url": base_url}}})
            return {r.name: r.status for r in run_live_checks([])}["STT"]

        assert status("http://127.0.0.1:8880/v1") == "pass"
        monkeypatch.setenv("GROQ_BASE_URL", "http://127.0.0.1:8880/v1")
        assert status("https://api.groq.com/openai/v1") == "skip"

    def test_mcp_servers_probed_per_configured_server(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config_readonly",
            lambda: {"mcp_servers": {"alpha": {"url": "https://x"},
                                     "beta": {"command": "foo"}}})
        probed = []
        monkeypatch.setattr(
            doctor_live, "_probe_mcp_server",
            lambda name, cfg, timeout: probed.append(name) or [("t", "d")])
        results = [r for r in run_live_checks([]) if r.name.startswith("MCP")]
        assert sorted(probed) == ["alpha", "beta"]
        assert len(results) == 2
        assert all(r.status == "pass" for r in results)

    @pytest.mark.parametrize("enabled", [False, 0, "false", "0", "no", "off"])
    def test_disabled_mcp_server_skipped_not_probed(self, monkeypatch, enabled):
        monkeypatch.setattr(
            "hermes_cli.config.load_config_readonly",
            lambda: {"mcp_servers": {"off": {"url": "https://x", "enabled": enabled},
                                     "on": {"command": "foo"}}})
        probed = []
        monkeypatch.setattr(
            doctor_live, "_probe_mcp_server",
            lambda name, cfg, timeout: probed.append(name) or [("t", "d")])
        issues: list[str] = []
        results = {r.name: r for r in run_live_checks(issues) if r.name.startswith("MCP")}
        assert probed == ["on"]
        assert results["MCP: off"].status == "skip"
        assert results["MCP: off"].detail == "(disabled in config)"
        assert results["MCP: on"].status == "pass"
        assert issues == []

    def test_tts_local_provider_skipped(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config_readonly",
            lambda: {"tts": {"provider": "edge"}})
        results = {r.name: r for r in run_live_checks([])}
        assert results["TTS"].status == "skip"

    def test_tts_openai_probed_with_key(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setattr(
            "hermes_cli.config.load_config_readonly",
            lambda: {"tts": {"provider": "openai"}})
        monkeypatch.setattr(
            doctor_live, "_http_get",
            lambda *a, **k: SimpleNamespace(status_code=200))
        results = {r.name: r for r in run_live_checks([])}
        assert results["TTS"].status == "pass"

    def test_stt_groq_probed_with_key(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        monkeypatch.setattr(
            "hermes_cli.config.load_config_readonly",
            lambda: {"stt": {"provider": "groq"}})
        monkeypatch.setattr(
            doctor_live, "_http_get",
            lambda *a, **k: SimpleNamespace(status_code=200))
        results = {r.name: r for r in run_live_checks([])}
        assert results["STT"].status == "pass"

    def test_stt_provider_configured_but_key_missing_warns(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config_readonly",
            lambda: {"stt": {"provider": "groq"}})
        results = {r.name: r for r in run_live_checks([])}
        assert results["STT"].status == "warn"

    def test_browser_probed_when_available(self, monkeypatch):
        monkeypatch.setattr(doctor_live, "_browser_available", lambda: True)
        monkeypatch.setattr(
            doctor_live, "_launch_browser_probe",
            lambda timeout: (True, "about:blank ok"))
        results = {r.name: r for r in run_live_checks([])}
        assert results["Browser"].status == "pass"


@pytest.mark.parametrize("kind", ["NO_PROXY", "no_proxy"])
@pytest.mark.parametrize("entry", ["[::1]", "[::1]:8080", "::1/128"])
def test_http_get_sanitizes_bracketed_ipv6_no_proxy(monkeypatch, kind, entry):
    # The Clash Verge / mihomo export from #118159: httpx 0.28.1 turns a bracketed or
    # CIDR IPv6 NO_PROXY entry into an unparseable mount pattern and raises InvalidURL
    # at client construction, before any request. doctor --live's _http_get must not.
    for key in ("NO_PROXY", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(kind, f"127.0.0.1,localhost,::1,{entry}")
    # A bare local-socket GET proves the client was constructible; 127.0.0.1's own
    # NO_PROXY membership keeps it out of any proxy's reach.
    with HTTPServer(("127.0.0.1", 0), _Probes) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            resp = doctor_live._http_get(
                f"http://127.0.0.1:{httpd.server_port}/", timeout=5.0)
            assert resp.status_code == 200
        finally:
            httpd.shutdown()
            thread.join(timeout=5)


def test_run_live_checks_sanitizes_clash_env_and_probes_pass(clash_env, monkeypatch):
    # Red-on-base end-to-end: _keyed_probe -> _http_get -> bare httpx.get raised
    # InvalidURL under this env; _run_one's catch-all dressed it up as
    # "(Invalid port: ':1]')" — a backend-failure verdict for a healthy service.
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")

    # Real HTTP origin: a 200 from an actual socket proves both client construction
    # and the request reaching a reachable origin. The remote-credential probes would
    # send real auth material or 401 without proving either.
    with HTTPServer(("127.0.0.1", 0), _Probes) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setitem(
                doctor_live._KEYED_PROBES, "Firecrawl",
                (f"http://127.0.0.1:{httpd.server_port}/v2/team/credit-usage",
                 "FIRECRAWL_API_KEY", "Bearer"))
            issues: list[str] = []
            results = {r.name: r for r in run_live_checks(issues)}
            assert results["Firecrawl"].status == "pass"
            assert issues == []
            assert "Invalid port" not in (results["Firecrawl"].detail or "")
        finally:
            httpd.shutdown()
            thread.join(timeout=5)
    # The seam rewrote the entry in place, the established pattern of this seam
    # (chat transports and run_probes already do exactly this).
    assert "[::1]" not in os.environ["NO_PROXY"]
    assert os.environ["no_proxy"] == "127.0.0.1,localhost,::1"


class TestLaunchBrowserProbe:
    """The probe launches through browser_exec's launcher and always stops what it started."""

    def _fake_launcher(self, monkeypatch, result):
        calls = []
        fake = ModuleType("browser.launcher")
        fake.launch_chromium = lambda key, **kw: calls.append(("launch", key, kw)) or result
        fake.stop_browser = lambda key: calls.append(("stop", key))
        monkeypatch.setitem(sys.modules, "browser.launcher", fake)
        return calls

    def test_success_stops_the_browser(self, monkeypatch):
        calls = self._fake_launcher(monkeypatch, (SimpleNamespace(cdp_url="ws://x"), None))

        ok, detail = doctor_live._launch_browser_probe(5.0)

        assert ok is True and "CDP ready" in detail
        assert [c[0] for c in calls] == ["launch", "stop"]
        assert calls[0][2]["timeout"] == 5.0 and calls[0][2]["ephemeral"] is True

    def test_launch_error_is_reported_and_still_stopped(self, monkeypatch):
        calls = self._fake_launcher(monkeypatch, (None, "Chromium exited: missing libnss3"))

        ok, detail = doctor_live._launch_browser_probe(5.0)

        assert ok is False and "libnss3" in detail
        assert [c[0] for c in calls] == ["launch", "stop"]


class TestFailureIsolation:
    def test_one_probe_raising_does_not_stop_others(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
        monkeypatch.setenv("FAL_KEY", "fal-test")

        def _get(url, headers=None, timeout=None):
            if "firecrawl" in url:
                raise RuntimeError("connection reset")
            return SimpleNamespace(status_code=200)

        monkeypatch.setattr(doctor_live, "_http_get", _get)
        issues: list[str] = []
        results = {r.name: r for r in run_live_checks(issues)}
        assert results["Firecrawl"].status == "fail"
        assert results["FAL"].status == "pass"

    def test_mcp_probe_failure_isolated_per_server(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config_readonly",
            lambda: {"mcp_servers": {"bad": {"url": "https://x"},
                                     "good": {"url": "https://y"}}})

        def _probe(name, cfg, timeout):
            if name == "bad":
                raise ConnectionError("refused")
            return [("tool", "desc")]

        monkeypatch.setattr(doctor_live, "_probe_mcp_server", _probe)
        results = {r.name: r for r in run_live_checks([])}
        assert results["MCP: bad"].status == "fail"
        assert results["MCP: good"].status == "pass"


class TestTimeoutHandling:
    def test_timeout_reported_as_fail(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")

        def _slow(*a, **k):
            raise TimeoutError("timed out")

        monkeypatch.setattr(doctor_live, "_http_get", _slow)
        results = {r.name: r for r in run_live_checks([])}
        assert results["Firecrawl"].status == "fail"
        assert "time" in (results["Firecrawl"].detail or "").lower()

    def test_probe_timeout_bounded_and_configurable(self, monkeypatch):
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
        monkeypatch.setattr(
            "hermes_cli.config.load_config_readonly",
            lambda: {"doctor": {"live_probe_timeout": 3}})
        seen = {}

        def _get(url, headers=None, timeout=None):
            seen["timeout"] = timeout
            return SimpleNamespace(status_code=200)

        monkeypatch.setattr(doctor_live, "_http_get", _get)
        run_live_checks([])
        assert seen["timeout"] == 3



class TestReadOnly:

    def test_skips_never_append_issues(self, capsys):
        issues: list[str] = []
        run_live_checks(issues)
        assert issues == []
