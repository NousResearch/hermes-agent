"""Pure URL helpers for Gemini and Vertex AI express endpoints.

Shared across core (Vertex Express detection, Gemini TTS, doctor/config probes,
OpenAI-compat subpath detection) and the Google model-provider plugin. Keep
import-light (stdlib only) so callers without the HTTP stack can import it.
"""

from __future__ import annotations

import re
from typing import Any, Optional
from urllib.parse import urlparse

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_GEMINI_STUDIO_HOST = "generativelanguage.googleapis.com"
_VERTEX_EXPRESS_HOST = "aiplatform.googleapis.com"
# A Vertex AI express-mode base, when the user configures one explicitly: aiplatform serves the
# same native API under ``{version}/publishers/google/models/…``; the base carries that prefix so
# every ``{base}/models/{model}:…`` builder (chat, tier probe, TTS) needs no path branching.
# The key itself never decides routing — Google now issues ``AQ.…`` keys for BOTH Google AI Studio
# and Vertex express mode (#115306), so an express key reaches aiplatform only via this base config.
VERTEX_EXPRESS_BASE_URL = "https://aiplatform.googleapis.com/v1beta1/publishers/google"

_API_VERSION_SEGMENT = re.compile(r"^v\d+(?:alpha|beta)?\d*$", re.IGNORECASE)


def _base_url_hostname(base_url: Any) -> str:
    """Lowercased URL hostname without the trailing dot, or ``""`` if absent.

    Substring checks on the whole URL accepted lookalikes such as
    ``generativelanguage.googleapis.com.evil.example``. ``urlparse`` ignores credentials and
    ports; the scheme-less form is common for configured host roots.
    """
    raw = str(base_url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw if raw.startswith("//") or "://" in raw else f"//{raw}")
        return (parsed.hostname or "").lower().rstrip(".")
    except ValueError:  # malformed bracketed host or authority
        return ""


def is_gemini_studio_base_url(base_url: Any) -> bool:
    """True only for the exact Google AI Studio (generativelanguage) hostname."""
    return _base_url_hostname(base_url) == _GEMINI_STUDIO_HOST


def is_vertex_express_base_url(base_url: str) -> bool:
    """An aiplatform host speaking the native API: the bare express surface, or its
    ``…/projects/{p}/locations/{l}`` form, which reaches models served only in ``global`` (Gemini 4)
    and which the OAuth ``vertex`` provider shares for Gemini. The URL does not say which credential
    goes with it: see ``uses_vertex_oauth_bearer``. An ``…/endpoints/openapi`` base is
    OpenAI-compatible and must stay off the native adapter."""
    normalized = str(base_url or "").strip().lower()
    host = _base_url_hostname(normalized)
    # Vertex project URLs also use {region}-aiplatform.googleapis.com.
    vertex = host == _VERTEX_EXPRESS_HOST or host.endswith(f"-{_VERTEX_EXPRESS_HOST}")
    return vertex and "/endpoints/" not in normalized


def uses_vertex_oauth_bearer(base_url: str, api_key: str) -> bool:
    """True when ``api_key`` is a Google OAuth2 access token, sent as ``Authorization: Bearer``.
    A project-scoped aiplatform base alone is not proof: Vertex express keys (``AIza…`` / ``AQ.…``)
    use that form too, and Vertex rejects them as bearers."""
    key = str(api_key or "").strip()
    if key.startswith("ya29."):
        return True
    return (is_vertex_express_base_url(base_url) and "/projects/" in str(base_url).lower()
            and not key.startswith(("AIza", "AQ.")))


def normalize_gemini_base_url(base_url: Optional[str]) -> str:
    """Gemini native base URL with the API version segment guaranteed. Google's own client treats the
    base as a host root and appends the version itself, so users configure ``GEMINI_BASE_URL`` (or a
    proxy root like ``http://localhost:4000/gemini``) that way; our request builders expect
    ``{base}/models/{model}:generateContent`` — without ``/v1beta`` that is a guaranteed 404. Trailing
    slashes and an ``/openai`` suffix are stripped; an existing version segment (``v1``, ``v1beta``,
    ``v1alpha``, ...) is kept; empty input returns ``DEFAULT_GEMINI_BASE_URL``. Only the LAST path
    segment is inspected, so ``.../v1beta/extra`` still gets ``/v1beta`` appended; this does not
    decide routing (see ``is_native_gemini_base_url``).

    A Vertex express base (``aiplatform.googleapis.com``, ``…/v1beta1`` or the full
    ``…/v1beta1/publishers/google``) is completed to the ``publishers/google`` form. The key never
    decides routing: Google issues ``AQ.…`` keys for both AI Studio and Vertex express mode
    (#115306), so an express key reaches aiplatform only through this explicit base configuration."""
    trimmed = str(base_url or "").strip().rstrip("/")
    trimmed = re.sub(r"/openai\Z", "", trimmed, flags=re.IGNORECASE).rstrip("/")
    if not trimmed:
        trimmed = DEFAULT_GEMINI_BASE_URL
    if is_vertex_express_base_url(trimmed):
        if trimmed.lower().endswith("/publishers/google"):
            return trimmed
        if "/projects/" not in trimmed.lower() and not _API_VERSION_SEGMENT.match(trimmed.rsplit("/", 1)[-1]):
            trimmed = f"{trimmed}/v1beta1"
        return f"{trimmed}/publishers/google"
    if _API_VERSION_SEGMENT.match(trimmed.rsplit("/", 1)[-1]):
        return trimmed
    return f"{trimmed}/v1beta"


def is_native_gemini_base_url(base_url: str) -> bool:
    """True when the endpoint speaks Gemini's native REST API (not ``/openai``)."""
    normalized = str(base_url or "").strip().rstrip("/").lower()
    if normalized.endswith("/openai"):
        return False
    return is_gemini_studio_base_url(base_url) or is_vertex_express_base_url(base_url)


def is_gemini_openai_compat_base_url(base_url: Any) -> bool:
    """True for Google AI Studio's OpenAI-compatible ``…/openai`` subpath."""
    normalized = str(base_url or "").strip().rstrip("/").lower()
    return bool(normalized) and is_gemini_studio_base_url(base_url) and normalized.endswith("/openai")


def gemini_accepts_parameters_json_schema(base_url: str) -> bool:
    """``FunctionDeclaration.parametersJsonSchema`` is sent to the ``v1beta`` surface of
    generativelanguage (absent from ``v1`` / ``v1alpha`` content.proto) and to Vertex AI's ``v1beta1``
    ``…/publishers/google``; other versions (Vertex ``v1`` included) and unknown proxies get the
    legacy ``parameters`` subset."""
    normalized = str(base_url or "").strip().rstrip("/").lower()
    if normalized.endswith("/v1beta"):
        return True
    return (is_vertex_express_base_url(normalized) and "/v1beta1/" in normalized
            and normalized.endswith("/publishers/google"))
