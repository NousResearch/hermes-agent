"""Tests for preserving benign base64url JSON pagination cursors in redaction."""
from __future__ import annotations

import base64
import json

from agent.redact import redact_sensitive_text


def _b64(obj: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode().rstrip("=")


def test_benign_json_pagination_cursor_is_preserved() -> None:
    cursor = _b64({"createdAt": "2026-01-15T10:00:00Z", "id": 4219})
    out = redact_sensitive_text(f"nextCursor={cursor}")
    assert cursor in out


def test_jwt_and_credential_json_segments_stay_masked() -> None:
    jwt = f"{_b64({'alg': 'HS256', 'typ': 'JWT'})}.{_b64({'sub': '1234', 'iat': 1700000000})}.sigvalue12345"
    header_only = _b64({"alg": "HS256", "typ": "JWT"})
    secret_json = _b64({"api_key": "sk-1234567890", "page": 2})
    for sample in (jwt, header_only, secret_json):
        out = redact_sensitive_text(f"val={sample}")
        assert sample not in out
