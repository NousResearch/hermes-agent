"""Payload-bound approval for native plugin tools (not connector effects)."""

import hmac
import json
import os
import re
import threading
from typing import Any

from agent.redact import redact_approval_display

_key_lock = threading.Lock()
_key: bytes | None = None
_sensitive = re.compile(r"secret|token|password|passwd|credential|auth|api.?key|otp|pin|code", re.I)
_safe_path = re.compile(r"[A-Za-z0-9_./-]{1,256}")
_action_name = re.compile(r"(?:read|write|create|update|delete|list|search|send|upload|download)(?:_[a-z]{1,20}){0,3}")


def _binding_key() -> bytes:
    global _key
    with _key_lock:
        if _key is None:
            _key = os.urandom(32)
        return _key


def canonical_args(args: dict[str, Any]) -> str:
    """Exact JSON types, independent of field order; rejects invalid numerical values."""
    return json.dumps(args, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _display_value(value: Any, key: str = "") -> Any:
    if _sensitive.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {k: _display_value(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_display_value(v) for v in value]
    if type(value) is bool or value is None or type(value) is int and -999 <= value <= 999:
        return value
    if isinstance(value, str):
        if key == "action" and _action_name.fullmatch(value):
            return value
        if key in {"path", "target"} and _safe_path.fullmatch(value) and not (
            _sensitive.search(value) or re.search(r"[0-9]{4,}", value)
        ):
            return value
    return "[REDACTED]"


def approval_payload(tool: str, rule: str, reason: str, snapshot: str) -> tuple[str, str]:
    """Use a process-local HMAC so persisted/transported keys cannot expose low-entropy secrets."""
    binding = json.dumps([tool, rule, snapshot], ensure_ascii=True, separators=(",", ":"))
    key = "payload_hmac_sha256:" + hmac.digest(_binding_key(), binding.encode(), "sha256").hex()
    display = redact_approval_display(json.dumps(_display_value(json.loads(snapshot)), ensure_ascii=True), force=True)
    if len(display) > 4000:
        display = display[:4000] + "… (truncated)"
    description = redact_approval_display(reason, force=True)
    description += "\n\nFinal tool arguments after all modifiers (values masked; redaction is best-effort): " + display
    return description, key
