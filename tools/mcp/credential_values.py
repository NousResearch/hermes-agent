"""The credentials a user configured for an MCP server, handed to the exact-value redactor.

A server that prints its own key gives the pattern rules nothing to go on when the key has no vendor
prefix. ``agent.redact_secret_sources`` masks registered values in logs, tool results and errors.
"""

import hashlib
import re
import urllib.parse
from collections.abc import Mapping
from typing import Any

from agent.redact_secret_sources import publish_secret_source_values
from hermes_constants import get_hermes_home

# A registered value is masked wherever it appears, so a value that also reads as ordinary text never
# registers: short ones, words and slugs (``postgres``, ``my-test-token``), numbers, paths, references.
_MIN_CHARS = 12
_WORD = r"(?:[A-Za-z][a-z]*|[A-Z]+)"
_PLAIN_TEXT_RE = re.compile(rf"{_WORD}(?:[-_.: ]+(?:{_WORD}|\d{{1,4}}))*+[-_.: ]*|[\d.,:+-]+")
_PATH_PART_RE = re.compile(rf"(?:{_WORD}\d{{0,5}}|\d{{1,4}})(?:[-_. ]+(?:{_WORD}\d{{0,5}}|\d{{1,4}}))*+")
_PATH_ROOT_RE = re.compile(r"/(?:home|Users|root|etc|var|opt|usr|run|tmp|mnt|srv|private|data|app)/|~[/\\]|\.{1,2}[/\\]|[A-Za-z]:[/\\]|\\\\")
_REFERENCE_RE = re.compile(r"\$\{[^}]*\}|\$[A-Z_][A-Z0-9_]*|<[^<>]*>|\{\{.*\}\}|%\w+%|(?:arn|vault):.*")
# The last word of an env or header name says what it holds: ``DD-APPLICATION-KEY``, ``X-Auth``, but not
# ``API_KEY_HEADER`` or ``SSH_KEY_PATH``. A bare ``KEY`` or ``SESSION`` is as often a setting.
_NAME_RE = re.compile(r"(?i)(?:.*[-_])?(?:auth|authorization|apikey|token|secret|password|passwd|pwd|pass|pat|credentials?|cookie)"
                      r"|.+[-_]key|.*[a-z](?:Key|Token|Secret|Password)|.*(?:APIKEY|PASSWORD)")


def _is_credential(value: str) -> bool:
    return (len(value) >= _MIN_CHARS and "://" not in value and not _PATH_ROOT_RE.match(value)
            and not _PLAIN_TEXT_RE.fullmatch(value) and not _REFERENCE_RE.fullmatch(value) and not _is_relative_path(value))


def _is_relative_path(value: str) -> bool:
    parts = [part.strip("-_. ") for part in re.split(r"[/\\]+", value)]
    return len(parts) > 1 and all(not part or _PATH_PART_RE.fullmatch(part) for part in parts)


def _bare_values(name: str, value: str) -> list[str]:
    """The secrets in one env or header value, as a server prints them: without ``Bearer`` or a cookie's name."""
    if name.lower() == "cookie":
        return [part.partition("=")[2].strip() for part in value.split(";")]
    value = re.sub(r"^[A-Za-z][\w-]*\s+(?=\S+$)", "", value.strip())
    return [re.sub(r"^token=", "", value).strip("\"'")]


def server_credentials(fields: Mapping[str, Any], url: str = "") -> list[str]:
    """The credential values among a server's configured env or headers, and in its URL query."""
    from agent.redact import _is_sensitive_url_param  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
    values = [bare for name, value in fields.items() if isinstance(value, str) and _NAME_RE.fullmatch(str(name))
              for bare in _bare_values(str(name), value)]
    for part in url.partition("#")[0].partition("?")[2].split("&"):
        name, _, raw = part.partition("=")
        if _is_sensitive_url_param(name):  # an HTTP error quotes the URL as configured, a server the decoded value
            values += [value for value in (raw, urllib.parse.unquote(raw)) if _is_credential(raw.replace("+", " ").strip())]
    return [value for value in dict.fromkeys(values) if _is_credential(value)]


def publish_server_credentials(server_name: str, fields: Mapping[str, Any], url: str = "") -> None:
    """Register them for the current profile until the process ends: a server still running after a key was
    rotated can print the old one. Off with ``security.redact_secrets: false``."""
    from agent.redact import _redact_enabled  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
    if not _redact_enabled():
        return
    for value in server_credentials(fields, url):
        publish_secret_source_values(get_hermes_home(), {"MCP_SECRET": value},
                                     origin=f"mcp:{server_name}:{hashlib.sha256(value.encode()).hexdigest()[:16]}")
