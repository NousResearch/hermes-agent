"""Masking for a URL a person typed and Hermes prints back (plugin and skill installs)."""

from __future__ import annotations

import re
from typing import Any

from agent.redact import _STRICT_URL_PARAM_RE, _is_sensitive_url_param
from agent.redaction.array_params import mask_array_params

_URL_PASSWORD_RE = re.compile(r"(://[^/\s?#@:\"]*:)[^/\s?#\"]+@")
_HTTP_USERINFO_RE = re.compile(r"(https?://)[^/\s?#\"]+@", re.IGNORECASE)
# A URL argument up to its login, in the spellings a browser or ``normalize_url_for_request`` repairs (``https:/``, ``//``,
# ``https:// ``). A browser reads ``\`` as ``/``: a host in front of one stays, and only a ``user:password`` after it goes.
_HOST_BACKSLASH = r"(?:\[[^\]/\\?#@]*\]|[^/\\?#@:]*)(?::\d*)?\\+"
_URL_ARG_LOGIN_RE = re.compile(
    r"^(?!\s*(?:view-source:\s*)?file:(?!//[^/]))"
    r"((?:(?:[^/\\?#@]*:[\x00-\x20\s]*|[\x00-\x20\s]*[/\\])[/\\][/\\\s]*+)?"
    rf"(?:{_HOST_BACKSLASH}(?=[^/\\?#@]*:))?)"
    rf"(?:[^/\\?#]+@|(?!{_HOST_BACKSLASH})[^/?#]+@)", re.IGNORECASE)


def _holds_credential(name: str) -> bool:
    return _is_sensitive_url_param(name) or name.casefold() == "rlkey"  # Dropbox's shared-link key


def mask_url_credentials(text: str) -> str:
    """*text* with only its URLs' credentials masked: any http(s) userinfo (a bare token looks like a
    username there), another scheme's password (``ssh://git@host`` stays), and credential-named query
    params. For display: the caller keeps the real URL for fetching."""
    if "://" not in text:
        return text
    text = _HTTP_USERINFO_RE.sub(r"\1***@", _URL_PASSWORD_RE.sub(r"\1***@", text))
    text = _STRICT_URL_PARAM_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}=***" if _holds_credential(m.group(2)) else m.group(0), text)
    return mask_array_params(text, _holds_credential)


def drop_url_logins(value: Any) -> Any:
    """A tool's URL argument (a URL, ``{"url": ...}``, or a list of them) without ``user:password@``, as a progress
    line shows it. The value is a URL as a whole, so one written without its scheme counts too."""
    if isinstance(value, str):
        return _URL_ARG_LOGIN_RE.sub(r"\1", value)
    if isinstance(value, list):
        return [drop_url_logins(item) for item in value]
    if isinstance(value, dict):
        return {k: drop_url_logins(v) if k in ("url", "href") else v for k, v in value.items()}
    return value


def reusable_source(source: str) -> str:
    """*source* for a command the user is told to run: a masked link cannot work there, so it is named instead."""
    return source if mask_url_credentials(source) == source else "<your original link>"
