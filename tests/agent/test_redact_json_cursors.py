"""Tests for preserving benign base64/base64url JSON tokens in redaction."""
from __future__ import annotations

import base64
import json

import agent.redact_cursors as redact_cursors
from agent.redact import _mask_token, redact_credential_shapes, redact_sensitive_text


def _b64url(obj: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode().rstrip("=")


def _b64std(obj: dict) -> str:
    return base64.b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode()


def test_benign_json_pagination_cursor_is_preserved() -> None:
    cursor = _b64url({"createdAt": "2026-01-15T10:00:00Z", "id": 4219})
    out = redact_sensitive_text(f"nextCursor={cursor}", force=True)
    assert out == f"nextCursor={cursor}"

    nested_cursor = _b64url({
        "lastEvaluatedKey": {"pk": {"S": "USER#1"}, "sk": {"S": "2026-01-01"}},
        "filters": {"status": ["open", "pending"], "limit": 25},
    })
    assert redact_sensitive_text(f"nextCursor={nested_cursor}", force=True) == f"nextCursor={nested_cursor}"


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
    assert out == payload


def test_padded_base64url_cursor_is_preserved() -> None:
    raw = json.dumps({"cursor": "ab?cde", "page": 3}, separators=(",", ":")).encode()
    cursor = base64.urlsafe_b64encode(raw).decode()
    assert cursor.endswith("=")
    out = redact_sensitive_text(f"cursor={cursor}", force=True)
    assert out == f"cursor={cursor}"


def test_jwt_and_credential_json_segments_stay_masked() -> None:
    jwt = f"{_b64url({'alg': 'HS256', 'typ': 'JWT'})}.{_b64url({'sub': '1234', 'iat': 1700000000})}.sigvalue12345"
    header_only = _b64url({"alg": "HS256", "typ": "JWT"})
    secret_json = _b64url({"api_key": "placeholder-value-1234", "page": 2})
    padded_secret_json = base64.urlsafe_b64encode(
        json.dumps({"api_key": "placeholder-val", "page": 2}, separators=(",", ":")).encode()
    ).decode()
    assert padded_secret_json.endswith("=")
    std_secret_json = _b64std({"api_key": "placeholder???>>>", "conditions": ["a/b+c"]})
    assert "+" in std_secret_json and "/" in std_secret_json
    std_jwt_header = _b64std({"alg": "HS256", "typ": "JWT", "note": "???>>>"})
    assert "+" in std_jwt_header and "/" in std_jwt_header

    for sample in (jwt, header_only, secret_json, padded_secret_json, std_secret_json, std_jwt_header):
        out = redact_sensitive_text(f"val={sample}", force=True)
        assert out == f"val={_mask_token(sample)}"

    # Verify the sensitive suffix after standard-base64 separators is masked too,
    # not left verbatim behind a partially masked prefix.
    for std_sample in (std_secret_json, std_jwt_header):
        split_at = min(idx for idx in (std_sample.find("+"), std_sample.find("/")) if idx != -1)
        tail = std_sample[split_at:]
        out = redact_sensitive_text(f"val={std_sample}", force=True)
        assert tail not in out


def test_nested_credential_and_secret_json_segments_stay_masked() -> None:
    nested_dict_secret = _b64url({"cursor": "p1", "meta": {"api_key": "placeholder-value-1234"}})
    nested_list_secret = _b64url({"page": 1, "items": [{"token": "short"}]})
    nested_jwt_claims = _b64url({"page": 1, "claims": {"sub": "user-42", "exp": 1900000000}})
    nested_s3_condition_token = _b64std({
        "expiration": "2026-12-31T23:59:59Z",
        "conditions": [
            {"bucket": "uploads-prod-12"},
            ["eq", "$x-amz-security-token", "placeholder???>>>a/b+c"],
        ],
    })
    assert "+" in nested_s3_condition_token and "/" in nested_s3_condition_token
    nested_std_secret = _b64std({"cursor": "???>>>", "nested": [{"client_secret": "a/b+c"}]})
    assert "+" in nested_std_secret and "/" in nested_std_secret
    value_secret_prefix = _b64url({"data": "sk-proj-" + "1234567890abcdefghijklmnop"})
    value_dsn_secret = _b64url({"dsn": "postgres://admin:supersecret123@db.internal/prod"})
    value_embedded_json_secret = _b64url({"x-meta": '{"api_key": "placeholder-value-1234"}'})
    value_nested_jwt = _b64url({
        "cursor": f"{_b64url({'alg': 'HS256', 'typ': 'JWT'})}.{_b64url({'sub': '1'})}.sigvalue12345"
    })

    for sample in (
        nested_dict_secret,
        nested_list_secret,
        nested_jwt_claims,
        nested_s3_condition_token,
        nested_std_secret,
        value_secret_prefix,
        value_dsn_secret,
        value_embedded_json_secret,
        value_nested_jwt,
    ):
        expected = f"val={_mask_token(sample)}"
        assert redact_sensitive_text(f"val={sample}", force=True) == expected
        # Outbound-file classification calls redact_credential_shapes with code_file=True.
        assert redact_credential_shapes(f"val={sample}", code_file=True, keep_phone_numbers=True) == expected


def test_excessively_nested_json_falls_back_conservatively(monkeypatch) -> None:
    deep_raw = ('{"a":' + "[" * 1200 + "]" * 1200 + "}").encode()
    deep_url = base64.urlsafe_b64encode(deep_raw).decode().rstrip("=")
    deep_std = base64.b64encode(b'{"note":"???>>>",' + b'"a":' + b"[" * 1200 + b"]" * 1200 + b"}").decode()
    assert "+" in deep_std or "/" in deep_std or deep_std.endswith("=")

    assert redact_sensitive_text(f"val={deep_url}", force=True) == f"val={_mask_token(deep_url)}"
    assert redact_sensitive_text(f"val={deep_std}", force=True) == f"val={_mask_token(deep_std)}"

    # Also verify conservative masking if json.loads itself raises RecursionError.
    def _raise_recursion_error(*_args, **_kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(redact_cursors.json, "loads", _raise_recursion_error)
    cursor = _b64url({"createdAt": "2026-01-15T10:00:00Z", "id": 4219})
    assert redact_sensitive_text(f"val={cursor}", force=True) == f"val={_mask_token(cursor)}"


def test_path_and_mixed_alphabet_boundaries_do_not_overconsume() -> None:
    header_only = _b64url({"alg": "HS256", "typ": "JWT"})
    url_text = f"https://example.com/{header_only}/profile"
    assert redact_sensitive_text(url_text, force=True) == f"https://example.com/{_mask_token(header_only)}/profile"

    mixed_text = f"ref={header_only}/my-profile"
    assert redact_sensitive_text(mixed_text, force=True) == f"ref={_mask_token(header_only)}/my-profile"
