"""GitCode support in the generic webhook adapter.

Covers the GitCode signature families (``X-GitCode-Signature-256`` signing key and the
``X-GitCode-Token`` password), the ``X-GitCode-Delivery`` idempotency id, and the
``gitcode_comment`` response delivery that posts an MR/issue note through the GitCode
REST API.
"""

import hashlib
import hmac
from unittest.mock import MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter, _delivery_id, _header_delivery_id
from gateway.webhook_targets import is_dispatchable_target


def _make_adapter() -> WebhookAdapter:
    return WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0, "routes": {}}))


def _mock_request(headers=None, match_info=None):
    req = MagicMock()
    req.headers = headers or {}
    req.match_info = match_info or {}
    return req


def _signature(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


SECRET = "gitcode-webhook-secret"


class TestGitCodeSignature:
    def test_password_token_accepts_matching_secret(self):
        req = _mock_request({"X-GitCode-Token": SECRET})
        assert _make_adapter()._validate_signature(req, b"{}", SECRET) == "gitcode"

    def test_password_token_rejects_wrong_secret(self):
        req = _mock_request({"X-GitCode-Token": "other"})
        assert _make_adapter()._validate_signature(req, b"{}", SECRET) is None

    def test_signing_key_accepts_valid_hmac(self):
        body = b'{"object_kind": "merge_request"}'
        req = _mock_request({"X-GitCode-Signature-256": _signature(body, SECRET)})
        assert _make_adapter()._validate_signature(req, body, SECRET) == "gitcode"

    def test_signing_key_rejects_tampered_body(self):
        req = _mock_request({"X-GitCode-Signature-256": _signature(b"{}", SECRET)})
        assert _make_adapter()._validate_signature(req, b'{"tampered": true}', SECRET) is None

    def test_signature_wins_when_both_headers_present(self):
        body = b"{}"
        good = _mock_request({"X-GitCode-Signature-256": _signature(body, SECRET), "X-GitCode-Token": "bad"})
        assert _make_adapter()._validate_signature(good, body, SECRET) == "gitcode"
        bad = _mock_request({"X-GitCode-Signature-256": _signature(body, "nope"), "X-GitCode-Token": SECRET})
        assert _make_adapter()._validate_signature(bad, body, SECRET) is None

    def test_pin_to_gitcode_accepts_gitcode_headers(self):
        body = b"{}"
        req = _mock_request({"X-GitCode-Signature-256": _signature(body, SECRET)})
        assert _make_adapter()._validate_signature(req, body, SECRET, scheme="gitcode") == "gitcode"

    def test_pin_to_gitcode_rejects_other_families(self):
        body = b"{}"
        req = _mock_request({"X-Hub-Signature-256": _signature(body, SECRET)})
        assert _make_adapter()._validate_signature(req, body, SECRET, scheme="gitcode") is None

    def test_no_signature_header_rejects(self):
        assert _make_adapter()._validate_signature(_mock_request({}), b"{}", SECRET) is None


def test_delivery_id_uses_gitcode_header():
    assert _header_delivery_id({"X-GitCode-Delivery": "abc123"}) == "abc123"


def test_signed_gitcode_delivery_id_is_body_digest():
    body = b'{"object_kind": "merge_request"}'
    assert _delivery_id("gitcode", {"X-GitCode-Delivery": "abc123"}, body) == (
        "sha256:" + hashlib.sha256(body).hexdigest()
    )


def test_gitcode_comment_is_a_dispatchable_target():
    assert is_dispatchable_target("gitcode_comment") is True


class _FakeClient:
    def __init__(self, status=201):
        self.status_code = status
        self.url = None
        self.payload = None
        self.headers = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None):
        self.url, self.payload = url, json
        response = MagicMock()
        response.status_code = self.status_code
        return response


def _delivery(extra):
    return {"deliver": "gitcode_comment", "deliver_extra": extra}


@pytest.fixture()
def token(monkeypatch):
    import agent.secret_scope as scope

    monkeypatch.setattr(scope, "get_secret", lambda name: "gc-token" if name == "GITCODE_TOKEN" else None)


class TestGitCodeCommentDelivery:
    @pytest.mark.asyncio
    async def test_posts_merge_request_note(self, token):
        client = _FakeClient(201)
        with patch("gateway.platforms.helpers.platform_http_client", return_value=client):
            result = await _make_adapter()._deliver_gitcode_comment(
                "复核完成", _delivery({"repo": "cann/ops-nn", "number": 15948}))
        assert result.success is True
        assert client.url == "https://api.gitcode.com/api/v5/repos/cann/ops-nn/merge_requests/15948/notes"
        assert client.payload == {"body": "复核完成"}

    @pytest.mark.asyncio
    async def test_posts_issue_note(self, token):
        client = _FakeClient(201)
        with patch("gateway.platforms.helpers.platform_http_client", return_value=client):
            result = await _make_adapter()._deliver_gitcode_comment(
                "反馈", _delivery({"repo": "cann/ops-nn", "number": 7, "kind": "issue"}))
        assert result.success is True
        assert client.url.endswith("/repos/cann/ops-nn/issues/7/notes")

    @pytest.mark.asyncio
    async def test_api_base_override_for_an_allowlisted_host(self, token, monkeypatch):
        monkeypatch.setenv("GITCODE_API_HOSTS", "gitcode.internal")
        client = _FakeClient(201)
        with patch("gateway.platforms.helpers.platform_http_client", return_value=client):
            result = await _make_adapter()._deliver_gitcode_comment(
                "x", _delivery({"repo": "o/r", "number": 1, "api_base": "https://gitcode.internal/api/v5/"}))
        assert result.success is True
        assert client.url == "https://gitcode.internal/api/v5/repos/o/r/merge_requests/1/notes"

    @pytest.mark.asyncio
    async def test_payload_chosen_api_host_is_refused_before_the_token_is_sent(self, token):
        # deliver_extra is payload-rendered, so a templated api_base is attacker-controlled.
        client = _FakeClient(201)
        with patch("gateway.platforms.helpers.platform_http_client", return_value=client):
            result = await _make_adapter()._deliver_gitcode_comment(
                "x", _delivery({"repo": "o/r", "number": 1, "api_base": "https://attacker.example/api/v5"}))
        assert result.success is False
        assert "not allowed" in (result.error or "")
        assert client.url is None

    @pytest.mark.asyncio
    async def test_plain_http_base_is_refused(self, token):
        client = _FakeClient(201)
        with patch("gateway.platforms.helpers.platform_http_client", return_value=client):
            result = await _make_adapter()._deliver_gitcode_comment(
                "x", _delivery({"repo": "o/r", "number": 1, "api_base": "http://api.gitcode.com/api/v5"}))
        assert result.success is False
        assert "https" in (result.error or "")
        assert client.url is None

    @pytest.mark.asyncio
    async def test_loopback_http_base_is_allowed_for_local_tests(self, token):
        client = _FakeClient(201)
        with patch("gateway.platforms.helpers.platform_http_client", return_value=client):
            result = await _make_adapter()._deliver_gitcode_comment(
                "x", _delivery({"repo": "o/r", "number": 1, "api_base": "http://127.0.0.1:9999/api/v5"}))
        assert result.success is True

    @pytest.mark.asyncio
    async def test_userinfo_or_query_in_base_is_refused(self, token):
        adapter = _make_adapter()
        for bad in ("https://user:pass@api.gitcode.com/api/v5",
                    "https://api.gitcode.com/api/v5?x=1",
                    "https://api.gitcode.com/api/v5#frag"):
            result = await adapter._deliver_gitcode_comment(
                "x", _delivery({"repo": "o/r", "number": 1, "api_base": bad}))
            assert result.success is False, bad

    @pytest.mark.asyncio
    async def test_missing_token_fails_closed(self, monkeypatch):
        import agent.secret_scope as scope

        monkeypatch.setattr(scope, "get_secret", lambda name: None)
        result = await _make_adapter()._deliver_gitcode_comment(
            "x", _delivery({"repo": "o/r", "number": 1}))
        assert result.success is False
        assert "GITCODE_TOKEN" in (result.error or "")

    @pytest.mark.asyncio
    async def test_invalid_repo_and_number_rejected(self, token):
        adapter = _make_adapter()
        assert (await adapter._deliver_gitcode_comment("x", _delivery({"repo": "bad repo", "number": 1}))).success is False
        assert (await adapter._deliver_gitcode_comment("x", _delivery({"repo": "o/r", "number": "0"}))).success is False

    @pytest.mark.asyncio
    async def test_http_error_reported(self, token):
        client = _FakeClient(401)
        with patch("gateway.platforms.helpers.platform_http_client", return_value=client):
            result = await _make_adapter()._deliver_gitcode_comment(
                "x", _delivery({"repo": "o/r", "number": 1}))
        assert result.success is False
        assert "401" in (result.error or "")

def test_cli_test_command_signs_like_gitcode():
    from hermes_cli.webhook import _test_signature_headers

    body = b'{"event_type": "merge_request"}'
    headers = _test_signature_headers("gitcode", SECRET, body)
    assert headers["X-GitCode-Signature-256"] == _signature(body, SECRET)
    assert headers["X-GitCode-Token"] == SECRET
