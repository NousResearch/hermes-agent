"""Preserve non-secret dotless base64/base64url JSON tokens during redaction."""
from __future__ import annotations

import base64
from collections.abc import Callable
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
_FULL_B64_RE = re.compile(r"[A-Za-z0-9+/_-]+={0,2}")
_B64_BOUNDARY_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/_-."
)


def is_json_cursor_segment(token: str) -> bool:
    """Return True when a dotless ``eyJ...`` token is non-secret base64/base64url JSON."""
    if not token or "." in token:
        return False
    has_std = "+" in token or "/" in token
    has_url = "-" in token or "_" in token
    if has_std and has_url:
        return False
    stripped = token.rstrip("=")
    pad_len = len(token) - len(stripped)
    if pad_len > 2 or "=" in stripped:
        return False
    padded = stripped + "=" * (-len(stripped) % 4)
    try:
        if has_std:
            raw = base64.b64decode(padded, validate=True)
        else:
            raw = base64.urlsafe_b64decode(padded)
        obj = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return False
    if not isinstance(obj, dict) or not obj:
        return False
    for key in obj:
        if not isinstance(key, str) or key in _JWT_STRUCTURAL_KEYS or _CURSOR_CREDENTIAL_KEY_RE.search(key):
            return False
    return True


def redact_jwt_segments(
    text: str,
    jwt_re: re.Pattern[str],
    mask_fn: Callable[[str], str],
) -> str:
    """Mask JWT-like ``eyJ...`` tokens while preserving benign base64/base64url JSON."""
    parts: list[str] = []
    pos = 0
    text_len = len(text)
    while True:
        match = jwt_re.search(text, pos)
        if match is None:
            parts.append(text[pos:])
            return "".join(parts)

        start, end = match.start(), match.end()
        parts.append(text[pos:start])
        token = match.group(0)

        if "." not in token and end < text_len and text[end] in "+/=":
            left_ok = start == 0 or text[start - 1] not in _B64_BOUNDARY_CHARS
            if left_ok:
                full_match = _FULL_B64_RE.match(text, start)
                if full_match is not None:
                    full_end = full_match.end()
                    right_ok = (
                        full_end == text_len
                        or (text[full_end] not in _B64_BOUNDARY_CHARS and text[full_end] != "=")
                    )
                    if right_ok and is_json_cursor_segment(full_match.group(0)):
                        parts.append(full_match.group(0))
                        pos = full_end
                        continue

        if is_json_cursor_segment(token):
            parts.append(token)
        else:
            parts.append(mask_fn(token))
        pos = end
