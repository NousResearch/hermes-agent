"""ElevenLabs error bodies → the vendor's own sentence, for every ElevenLabs speech path.

ElevenLabs answers a refused request with ``{"detail": {"message": "Invalid API key", ...}}`` (or a
flat ``{"detail": "..."}``); the Python SDK raises ``ApiError`` carrying ``status_code`` and that body.
Scribe STT and the TTS providers both report it as ``"<label> error (HTTP <code>): <message>"``.
"""

from __future__ import annotations

from typing import Any


def elevenlabs_error_detail(err_body: Any) -> str:
    """The message inside an ElevenLabs error body, else ``""``."""
    if not isinstance(err_body, dict):
        return ""
    error_value = err_body.get("detail") or err_body.get("error")
    if isinstance(error_value, dict):
        return str(error_value.get("message") or error_value)
    return str(error_value) if error_value else ""


def elevenlabs_api_failure(label: str, exc: Exception) -> Exception:
    """An SDK ``ApiError`` as ``RuntimeError("<label> error (HTTP n): <message>")``; any other
    exception is returned unchanged."""
    status = getattr(exc, "status_code", None)
    if status is None:
        return exc
    detail = elevenlabs_error_detail(getattr(exc, "body", None)) or str(getattr(exc, "body", "") or exc)
    return RuntimeError(f"{label} error (HTTP {status}): {detail}")
