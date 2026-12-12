"""Preserve non-secret dotless base64url JSON pagination cursors during redaction."""
from __future__ import annotations

import base64
import json
import re

_JWT_STRUCTURAL_KEYS = frozenset({
    "alg", "typ", "cty", "enc", "kid", "jku", "jwk", "x5u", "x5c", "x5t", "x5t#S256",
    "crit", "zip", "epk", "iss", "sub", "aud", "exp", "nbf", "iat", "jti",
})
_CURSOR_CREDENTIAL_KEY_RE = re.compile(
    r"(?:token|secret|passw|pwd|auth|credential|session|cookie|signature|private|api_?key|access_?key)",
    re.IGNORECASE,
)


def is_json_cursor_segment(token: str) -> bool:
    """Return True when a dotless ``eyJ...`` token is a non-secret base64url JSON cursor."""
    if "." in token:
        return False
    try:
        decoded = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("utf-8")
        obj = json.loads(decoded)
    except (ValueError, UnicodeDecodeError):
        return False
    if not isinstance(obj, dict) or not obj:
        return False
    for key in obj:
        if not isinstance(key, str) or key in _JWT_STRUCTURAL_KEYS or _CURSOR_CREDENTIAL_KEY_RE.search(key):
            return False
    return True
