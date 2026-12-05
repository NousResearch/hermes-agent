"""Foil fleet lifecycle callbacks use a Stripe-style signed header.

``Foil-Signature: t=<unix seconds>,v1=<lowercase hex HMAC-SHA256>`` over
``"{t}.{raw_body}"``.  These tests pin the accepted formats and the
rejection paths so the GitHub / GitLab / Svix / generic schemes keep
working unchanged.
"""

import hashlib
import hmac
import json
import time
from types import SimpleNamespace

from multidict import CIMultiDict

from gateway.platforms.webhook import WebhookAdapter


def _adapter() -> WebhookAdapter:
    # _validate_signature only touches request.headers, so no config needed.
    return WebhookAdapter.__new__(WebhookAdapter)


def _request(headers: dict):
    return SimpleNamespace(headers=CIMultiDict(headers))


def _foil_signature(secret: str, body: bytes, timestamp: int | None = None) -> str:
    stamp = str(int(time.time()) if timestamp is None else timestamp)
    mac = hmac.new(secret.encode(), stamp.encode() + b"." + body, hashlib.sha256).hexdigest()
    return f"t={stamp},v1={mac}"


SECRET = "foil-test-secret"
BODY = json.dumps(
    {
        "event_id": "evt-1",
        "fleet_id": "redesign-83",
        "task_id": "t-1",
        "event_type": "decision",
        "time": "2026-12-04T21:00:00Z",
        "summary": "needs the owner",
        "status": "blocked",
    },
    separators=(",", ":"),
).encode()


def test_accepts_valid_foil_signature():
    adapter = _adapter()
    request = _request({"Foil-Signature": _foil_signature(SECRET, BODY)})
    assert adapter._validate_signature(request, BODY, SECRET) is True


def test_rejects_tampered_body():
    adapter = _adapter()
    request = _request({"Foil-Signature": _foil_signature(SECRET, BODY)})
    assert adapter._validate_signature(request, BODY + b" ", SECRET) is False


def test_rejects_wrong_secret():
    adapter = _adapter()
    request = _request({"Foil-Signature": _foil_signature("other-secret", BODY)})
    assert adapter._validate_signature(request, BODY, SECRET) is False


def test_rejects_stale_timestamp():
    adapter = _adapter()
    stamp = int(time.time()) - 3600
    request = _request({"Foil-Signature": _foil_signature(SECRET, BODY, stamp)})
    assert adapter._validate_signature(request, BODY, SECRET) is False


def test_accepts_any_v1_during_rotation():
    adapter = _adapter()
    good = _foil_signature(SECRET, BODY)
    stamp = good.split(",")[0]
    rotated = f"{stamp},v1={ '0' * 64 },{good.split(',')[1]}"
    request = _request({"Foil-Signature": rotated})
    assert adapter._validate_signature(request, BODY, SECRET) is True


def test_rejects_malformed_header():
    adapter = _adapter()
    for header in ("", "garbage", "t=abc,v1=deadbeef", "v1=deadbeef"):
        if not header:
            continue
        request = _request({"Foil-Signature": header})
        assert adapter._validate_signature(request, BODY, SECRET) is False


def test_github_scheme_still_works():
    adapter = _adapter()
    sig = "sha256=" + hmac.new(SECRET.encode(), BODY, hashlib.sha256).hexdigest()
    request = _request({"X-Hub-Signature-256": sig})
    assert adapter._validate_signature(request, BODY, SECRET) is True


def test_generic_scheme_still_works():
    adapter = _adapter()
    sig = hmac.new(SECRET.encode(), BODY, hashlib.sha256).hexdigest()
    request = _request({"X-Webhook-Signature": sig})
    assert adapter._validate_signature(request, BODY, SECRET) is True
