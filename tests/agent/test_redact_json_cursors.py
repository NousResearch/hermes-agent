"""Tests for preserving benign base64/base64url JSON tokens in redaction."""
from __future__ import annotations

import base64
import json

from agent.redact import redact_sensitive_text


def _b64url(obj: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode().rstrip("=")


def _b64std(obj: dict) -> str:
    return base64.b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode()


def test_benign_json_pagination_cursor_is_preserved() -> None:
    cursor = _b64url({"createdAt": "2026-01-15T10:00:00Z", "id": 4219})
    out = redact_sensitive_text(f"nextCursor={cursor}", force=True)
    assert cursor in out


def test_s3_presigned_post_standard_base64_policy_is_preserved() -> None:
    # Crafted so standard base64 includes '+', '/', and '==' padding, plus an
    # internal 'eyJ' substring after '+'/'/' to verify full-run consumption.
    policy = _b64std({
        "expiration": "2026-12-31T23:59:59Z",
        "conditions": [
            {"bucket": "uploads-prod-12"},
            ["starts-with", "$key", "user/uploads/???>>>"],
            {"x-meta": '{"nested":1}'},
            ["content-length-range", 0, 10485760],
        ],
    })
    assert "+" in policy and "/" in policy and policy.endswith("=")
    payload = json.dumps({"url": "https://s3.amazonaws.com/uploads-prod-1", "fields": {"Policy": policy}})
    out = redact_sensitive_text(payload, force=True)
    assert policy in out


def test_padded_base64url_cursor_is_preserved() -> None:
    raw = json.dumps({"cursor": "ab?cde", "page": 3}, separators=(",", ":")).encode()
    cursor = base64.urlsafe_b64encode(raw).decode()
    assert cursor.endswith("=")
    out = redact_sensitive_text(f"cursor={cursor}", force=True)
    assert cursor in out


def test_jwt_and_credential_json_segments_stay_masked() -> None:
    jwt = f"{_b64url({'alg': 'HS256', 'typ': 'JWT'})}.{_b64url({'sub': '1234', 'iat': 1700000000})}.sigvalue12345"
    header_only = _b64url({"alg": "HS256", "typ": "JWT"})
    secret_json = _b64url({"api_key": "placeholder-value-1234", "page": 2})
    std_secret_json = _b64std({"api_key": "placeholder???>>>", "conditions": ["a/b+c"]})
    assert "+" in std_secret_json or "/" in std_secret_json
    std_jwt_header = _b64std({"alg": "HS256", "typ": "JWT", "note": "???>>>"})
    for sample in (jwt, header_only, secret_json, std_secret_json, std_jwt_header):
        out = redact_sensitive_text(f"val={sample}", force=True)
        assert sample not in out
