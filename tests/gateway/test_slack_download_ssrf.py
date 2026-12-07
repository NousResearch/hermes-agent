"""SSRF regression tests for inbound Slack file downloads.

``_download_slack_file`` / ``_download_slack_file_bytes`` attach the bot
token and follow redirects, so they must validate the destination (CWE-918)
exactly like the already-guarded outbound ``send_image`` path: a pre-flight
``is_safe_url`` check plus a per-redirect guard.
"""
import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.platforms.base import ssrf_redirect_guard
from plugins.platforms.slack.adapter_file_urls import is_slack_file_url


def _ensure_slack_mock():
    """Install mock slack modules so SlackAdapter can be imported."""
    if "slack_bolt" not in sys.modules:
        for name in (
            "slack_bolt",
            "slack_bolt.adapter",
            "slack_bolt.adapter.socket_mode",
            "slack_bolt.adapter.socket_mode.async_handler",
            "slack_bolt.async_app",
            "slack_sdk",
            "slack_sdk.web",
            "slack_sdk.web.async_client",
            "slack_sdk.errors",
        ):
            sys.modules.setdefault(name, MagicMock())


_ensure_slack_mock()

from plugins.platforms.slack.adapter import SlackAdapter


def _fake_adapter():
    self = SlackAdapter.__new__(SlackAdapter)
    self.config = SimpleNamespace(token="xoxb-test-token")
    self._team_clients = {}
    return self


class _NetworkTouched(RuntimeError):
    pass


class _RecordingClient:
    """Captures AsyncClient kwargs; refuses to perform real I/O."""

    last_kwargs = None

    def __init__(self, **kwargs):
        type(self).last_kwargs = kwargs

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, *args, **kwargs):
        raise _NetworkTouched("network access attempted")


@pytest.mark.parametrize(
    "method_name",
    ["_download_slack_file", "_download_slack_file_bytes"],
)
def test_unsafe_url_blocked_before_network(monkeypatch, method_name):
    from utils import url_safety

    calls = {"checked": []}

    def fake_is_safe_url(url, *a, **k):
        calls["checked"].append(url)
        return False

    monkeypatch.setattr(url_safety, "is_safe_url", fake_is_safe_url)

    # If the guard is bypassed, the fake client raises _NetworkTouched; a
    # correct implementation raises ValueError *before* touching httpx.
    monkeypatch.setattr("httpx.AsyncClient", _RecordingClient)

    self = _fake_adapter()
    method = getattr(self, method_name)
    args = ("http://169.254.169.254/latest/meta-data/", ".jpg") \
        if method_name == "_download_slack_file" \
        else ("http://169.254.169.254/latest/meta-data/",)

    with pytest.raises(ValueError):
        asyncio.run(method(*args))

    assert calls["checked"], "download must call is_safe_url before fetching"


@pytest.mark.parametrize(
    "method_name",
    ["_download_slack_file", "_download_slack_file_bytes"],
)
def test_redirect_guard_is_wired(monkeypatch, method_name):
    from utils import url_safety

    monkeypatch.setattr(url_safety, "is_safe_url", lambda *a, **k: True)
    monkeypatch.setattr("httpx.AsyncClient", _RecordingClient)

    self = _fake_adapter()
    method = getattr(self, method_name)
    args = ("https://files.slack.com/files-pri/T1-F1/x.jpg", ".jpg") \
        if method_name == "_download_slack_file" \
        else ("https://files.slack.com/files-pri/T1-F1/x.jpg",)

    # The fake client raises when .get() is called; we only care that the
    # client was constructed with the redirect guard hook.
    with pytest.raises(_NetworkTouched):
        asyncio.run(method(*args))

    kwargs = _RecordingClient.last_kwargs
    assert kwargs is not None
    hooks = kwargs.get("event_hooks", {})
    assert ssrf_redirect_guard in hooks.get("response", []), (
        "AsyncClient must register ssrf_redirect_guard to block "
        "redirect-based SSRF"
    )


# ---------------------------------------------------------------------------
# Slack-CDN allowlist (follow-up hardening on top of #44026)
#
# ``url_private`` / ``url_private_download`` legitimately only ever point at
# the Slack CDN. Because the download attaches the bot token as a Bearer
# header, a forged file object (malicious workspace app / compromised event
# stream) pointing at ANY public host would exfiltrate the token — a hole the
# generic private-IP SSRF check cannot close. The adapter therefore refuses
# every non-Slack-CDN https URL up front.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("url, allowed", [
    # Every allowlisted host also routes /api/<method> to the Web API (probed live:
    # invalid_auth JSON for a fake token), so a forged file URL must not reach it.
    ("https://files-origin.slack.com/api/auth.test", False),
    ("https://slack.com/api/chat.postMessage", False),
    ("https://files.slack.com//api/auth.test", False),
    ("https://acme.slack.com/%61pi/auth.test", False),
    ("https://slack.com/files-pri/T1-F1/../../api/auth.test", False),
    ("https://slack.com/API/auth.test", False),
    # httpx sends a backslash raw and Slack routes it as "/" (probed live: invalid_auth).
    ("https://slack.com/\\api/auth.test", False),
    ("https://slack.com/files-pri/T1-F1/..\\..\\api/auth.test", False),
    # Slack treats ".;x"/"..;x" as dot segments, and urlparse hides a last segment's ";..."
    # from .path (probed live: invalid_auth).
    ("https://slack.com/.;/api/auth.test", False),
    ("https://slack.com/x/..;/api/auth.test", False),
    ("https://slack.com/x;\\..\\api\\auth.test", False),
    # Slack strips /intl/<locale>/ before routing (probed live: invalid_auth), so only file
    # routes pass; any other path on a Slack host is refused.
    ("https://slack.com/intl/en-gb/api/auth.test", False),
    ("https://slack.com/files-pri/T1-F1/..;/..;/intl/en-gb/api/auth.test", False),
    ("https://api.slack.com/scim/v2/Users", False),
    ("https://files.slack.com/report.pdf", False),
    # unquote() and urlsplit() under a file root: %-encoded dots, and a ";" hiding the rest.
    ("https://slack.com/files-pri/T1-F1/%2e%2e/%2e%2e/api/auth.test", False),
    ("https://slack.com/files-pri/T1-F1;\\..\\..\\api\\auth.test", False),
    # A bare or ";"-prefixed root reaches Slack's web app, not the file service.
    ("https://slack.com/files-pri", False),
    ("https://files.slack.com/files-tmb/", False),
    ("https://slack.com/;/files-pri/T1-F1/x.png", False),
    # A file path is not enough: the host must still be Slack's, over https.
    ("https://evil.example.com/files-pri/T0123-F0456/image.png", False),
    ("https://files.slack.com.evil.example.com/files-pri/T0123-F0456/image.png", False),
    ("http://files.slack.com/files-pri/T0123-F0456/image.png", False),
    ("https://files.slack.com/files-pri/T0123-F0456/api.pdf", True),
    ("https://files.slack.com/files-pri/T0123-F0456/download/report.pdf", True),
    ("https://files-origin.slack.com/files-pri/T0123-F0456/image.png", True),
    ("https://files.slack-files.com/files-tmb/T0123-F0456/x_360.png", True),
])
def test_cdn_allowlist_refuses_web_api_paths(url, allowed):
    """The bot token goes to Slack file paths only, never to a Web API method (centaur#2164)."""
    assert is_slack_file_url(url) is allowed


# ---------------------------------------------------------------------------
# Connect-time DNS pinning (composition with #57860): a Slack-CDN hostname
# whose DNS answer flips from public at preflight to a metadata IP at connect
# time must be blocked before any TCP connect is attempted.
# ---------------------------------------------------------------------------


