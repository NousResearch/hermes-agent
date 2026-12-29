"""Preserve non-secret dotless base64/base64url JSON tokens during redaction."""
from __future__ import annotations

import base64
from collections.abc import Callable
from contextvars import ContextVar
import json
import re

_JWT_STRUCTURAL_KEYS = frozenset({
    "alg", "typ", "cty", "enc", "kid", "jku", "jwk", "x5u", "x5c", "x5t", "x5t#s256",
    "crit", "zip", "epk", "iss", "sub", "aud", "exp", "nbf", "iat", "jti",
})
_CURSOR_CREDENTIAL_KEY_RE = re.compile(
    r"(?:token|secret|passw|pwd|auth|credential|session|cookie|signature|private|bearer|jwt"
    r"|(?:api|access|signing|client|encryption|master|ssh|pem)[-_]?key"
    r"|(?:^|[_-])pass(?:$|[_-]))",
    re.IGNORECASE,
)
_FULL_B64_RE = re.compile(r"[A-Za-z0-9+/_-]+={0,2}")
_B64_BOUNDARY_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/_-."
)
_MAX_CURSOR_TOKEN_LEN = 8192
_MAX_JSON_DEPTH = 8
_MAX_JSON_NODES = 128

_IN_CURSOR_SCREEN: ContextVar[bool] = ContextVar("_IN_CURSOR_SCREEN", default=False)


def _is_single_alphabet_b64(token: str) -> bool:
    has_std = "+" in token or "/" in token
    has_url = "-" in token or "_" in token
    return not (has_std and has_url)


def _parse_b64_span(token: str) -> tuple[str, bool] | None:
    if not token or "." in token or not _is_single_alphabet_b64(token):
        return None
    stripped = token.rstrip("=")
    pad_len = len(token) - len(stripped)
    if pad_len > 2 or "=" in stripped or len(stripped) % 4 == 1:
        return None
    if pad_len and len(token) % 4 != 0:
        return None
    has_std = "+" in token or "/" in token
    return stripped + "=" * (-len(stripped) % 4), has_std


def _exceeds_json_depth(text: str, max_depth: int) -> bool:
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                return True
        elif ch in "}]":
            depth -= 1
            if depth < 0:
                return True
    return False


def _is_safe_key(key: object) -> bool:
    if not isinstance(key, str) or not key:
        return False
    return (
        key.casefold() not in _JWT_STRUCTURAL_KEYS
        and _CURSOR_CREDENTIAL_KEY_RE.search(key) is None
    )


def _is_safe_json_structure(obj: object) -> bool:
    if not isinstance(obj, dict) or not obj:
        return False
    stack: list[tuple[object, int]] = [(obj, 1)]
    nodes = 0
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if depth > _MAX_JSON_DEPTH or nodes > _MAX_JSON_NODES:
            return False
        if isinstance(node, dict):
            for key, value in node.items():
                if not _is_safe_key(key):
                    return False
                if isinstance(value, (dict, list)):
                    stack.append((value, depth + 1))
                elif (
                    isinstance(value, str)
                    and value.startswith("$")
                    and _CURSOR_CREDENTIAL_KEY_RE.search(value)
                ):
                    return False
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))
                elif (
                    isinstance(item, str)
                    and item.startswith("$")
                    and _CURSOR_CREDENTIAL_KEY_RE.search(item)
                ):
                    return False
    return True


def _decoded_contains_secret(decoded: str) -> bool:
    from agent.redact import redact_credential_shapes

    ctx_token = _IN_CURSOR_SCREEN.set(True)
    try:
        return (
            redact_credential_shapes(
                decoded,
                force=True,
                code_file=False,
                redact_url_credentials=True,
                keep_phone_numbers=True,
            )
            != decoded
        )
    finally:
        _IN_CURSOR_SCREEN.reset(ctx_token)


def is_json_cursor_segment(token: str) -> bool:
    """Return True when a dotless ``eyJ...`` token is non-secret base64/base64url JSON."""
    if not token or len(token) > _MAX_CURSOR_TOKEN_LEN:
        return False
    parsed = _parse_b64_span(token)
    if parsed is None:
        return False
    padded, has_std = parsed
    try:
        if has_std:
            raw = base64.b64decode(padded, validate=True)
        else:
            raw = base64.urlsafe_b64decode(padded)
        decoded = raw.decode("utf-8")
        if _exceeds_json_depth(decoded, _MAX_JSON_DEPTH):
            return False
        obj = json.loads(decoded)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return False
    if not _is_safe_json_structure(obj):
        return False
    return not _decoded_contains_secret(decoded)


def _expand_candidate_span(
    text: str,
    start: int,
    end: int,
    token: str,
) -> tuple[str, int]:
    """Expand a dotless ``eyJ...`` match across a contiguous single-alphabet base64 run."""
    text_len = len(text)
    if "." in token or end >= text_len or text[end] not in "+/=":
        return token, end
    if start > 0 and text[start - 1] in _B64_BOUNDARY_CHARS:
        return token, end
    full_match = _FULL_B64_RE.match(text, start)
    if full_match is None:
        return token, end
    full_end = full_match.end()
    if full_end < text_len and (
        text[full_end] in _B64_BOUNDARY_CHARS or text[full_end] == "="
    ):
        return token, end
    full_token = full_match.group(0)
    if not _is_single_alphabet_b64(full_token):
        return token, end
    return full_token, full_end


def redact_jwt_segments(
    text: str,
    jwt_re: re.Pattern[str],
    mask_fn: Callable[[str], str],
) -> str:
    """Mask JWT-like ``eyJ...`` tokens while preserving benign base64/base64url JSON."""
    if _IN_CURSOR_SCREEN.get():
        return jwt_re.sub(lambda m: mask_fn(m.group(0)), text)
    parts: list[str] = []
    pos = 0
    while True:
        match = jwt_re.search(text, pos)
        if match is None:
            parts.append(text[pos:])
            return "".join(parts)

        start, end = match.start(), match.end()
        parts.append(text[pos:start])
        candidate, candidate_end = _expand_candidate_span(
            text, start, end, match.group(0)
        )

        if is_json_cursor_segment(candidate):
            parts.append(candidate)
        else:
            parts.append(mask_fn(candidate))
        pos = candidate_end
