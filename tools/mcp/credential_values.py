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
# registers: short ones, words and slugs (``postgres``, ``my-test-token``), numbers, emails, references,
# and paths and file names, which the agent could no longer open.
_MIN_CHARS = 12
_WORD = r"(?:[A-Za-z][a-z]*|[A-Z]+)"
_PLAIN_TEXT_RE = re.compile(rf"{_WORD}(?:[-_.: ]+(?:{_WORD}|\d{{1,4}}))*+[-_.: ]*|[\d.,:+-]+")
_CAMEL = r"(?:[A-Z]?[a-z]+(?:[A-Z][a-z]{2,})*|[A-Z]+)"
_PATH_PART_RE = re.compile(rf"(?:{_CAMEL}\d{{0,5}}|\d{{1,4}})(?:[-_. ]+(?:{_CAMEL}\d{{0,5}}|\d{{1,4}}))*+")
# A first folder of two or more letters (``/workspace/``, ``/MyData/``): a random key that starts with ``/`` has none.
_PATH_ROOT_RE = re.compile(r"/(?=[A-Za-z]{2})[A-Z]?[a-z]+(?:[A-Z][a-z]+)*\d{0,3}/|~[/\\]|\.{1,2}[/\\]|[A-Za-z]:[/\\]|\\\\")
_FILE_NAME_RE = re.compile(
    r"[\w .,@+~()/\\:-]+\.(?i:pem|key|crt|cer|der|csr|p8|p12|pfx|ppk|pub|asc|gpg|pgp|sig|jks|keystore|truststore|kdbx|keytab|jwk|jwks"
    r"|json|jsonl|json5|ya?ml|toml|ini|conf|config|cfg|cnf|env|properties|plist|xml|txt|md|rst|csv|tsv|log|pdf|docx?|xlsx?|pptx?|html?"
    r"|png|jpe?g|gif|svg|webp|sh|bash|zsh|ps1|bat|cmd|exe|py|js|mjs|cjs|ts|rb|go|rs|java|jar|php|sql|db|sqlite3?|sock|lock|dat|bin|bak"
    r"|zip|tar|gz|tgz|bz2|xz|7z|parquet)")
_EMAIL_RE = re.compile(r"[\w.+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}")
_REFERENCE_RE = re.compile(r"\$\{[^}]*\}|\$[A-Z_][A-Z0-9_]*|<[^<>]*>|\{\{.*\}\}|%\w+%|(?:arn|vault):.*")
# The last word of an env or header name says what it holds: ``DD-APPLICATION-KEY``, ``X-Auth``, ``DB_PW``, but not
# ``API_KEY_HEADER`` or ``SSH_KEY_PATH``. The redactor's own name check reads that word; these are the names it leaves out.
_LAST_WORD_RE = re.compile(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])")
_MORE_NAMES_RE = re.compile(r"(?i)(?:.*[-_])?(?:authorization|pwd|pat|credentials|cookie)|.*[a-z](?:key|token|secret)")
# These names hold an identifier (``PLATFORM2026X``) or a header's name as often as a secret, so only a
# random-looking value registers. ``COSMOS_PRIMARY_KEY`` is not one of them: it holds a real credential.
_IDENTIFIER_NAME_RE = re.compile(r"(?i)(?:.*[-_.])?(?:project|tenant|cache)[-_.]?key")
_HEADER_NAME_RE = re.compile(r"(?i).+[-_]header")
_IDENTIFIER_PART = rf"(?:{_CAMEL}\d{{0,8}}[A-Za-z]{{0,2}}|\d{{1,8}}[A-Za-z]{{0,2}}\d{{0,2}})"
_IDENTIFIER_RE = re.compile(rf"{_IDENTIFIER_PART}(?:[-_.:/ ]+{_IDENTIFIER_PART})*+")
_OPAQUE_TOKEN_RE = re.compile(r"[\w.~+/=-]+")
# ``9f8a7b6c.1b0c9d8e`` reads as a host name too, but a real one ends in a word or has only identifier-like
# labels (``redis2.cache.node01``). A password may look like anything, so its name decides.
_HOST_RE = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+")
_PASSWORD_NAME_RE = re.compile(r"(?i).*(?:password|passwd|pass|pwd|pw)[-_.]?\d*")


def _is_credential(value: str) -> bool:
    return (len(value) >= _MIN_CHARS and "://" not in value and not _is_file_or_email(value)
            and not _PLAIN_TEXT_RE.fullmatch(value) and not _REFERENCE_RE.fullmatch(value) and not _is_relative_path(value))


def _is_file_or_email(value: str) -> bool:
    return bool(_PATH_ROOT_RE.match(value) or _FILE_NAME_RE.fullmatch(value) or _EMAIL_RE.fullmatch(value))


def _is_host_setting(name: str, value: str) -> bool:
    return bool(_HOST_RE.fullmatch(value) and not _PASSWORD_NAME_RE.fullmatch(name)
                and (value.rpartition(".")[2].isalpha() or _IDENTIFIER_RE.fullmatch(value)))


def _is_relative_path(value: str) -> bool:
    parts = [part.strip("-_. ") for part in re.split(r"[/\\]+", value)]
    return len(parts) > 1 and all(not part or _PATH_PART_RE.fullmatch(part) for part in parts)


def _bare_values(name: str, value: str) -> list[str]:
    """The secrets in one env or header value, as a server prints them: without ``Bearer`` or a cookie's name."""
    if name.lower() == "cookie":
        return [part.partition("=")[2].strip().strip('"') for part in value.split(";")]
    value = re.sub(r"^[A-Za-z][\w-]*\s+(?=\S+$)", "", value.strip())
    return [re.sub(r"^token=", "", value).strip("\"'")]


def _is_credential_name(name: str) -> bool:
    """A bare ``KEY`` or ``SESSION`` is as often a setting, and so is a plural (``PROJECT_KEYS``, ``MAX_TOKENS``)."""
    from agent.redact import _key_has_secret_keyword  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
    word = _LAST_WORD_RE.split(name)[-1]
    is_plural = word[-1:] in ("s", "S") and _key_has_secret_keyword(word[:-1])
    return bool(_MORE_NAMES_RE.fullmatch(name)) or (name.lower() != "key" and not is_plural and _key_has_secret_keyword(word))


def _named_credentials(name: str, value: str) -> list[str]:
    if _HEADER_NAME_RE.fullmatch(name):  # ``Bearer <token>`` or a whole ``X-Api-Key: <token>`` line
        return [bare for bare in _bare_values(name, re.sub(r"^[A-Za-z][\w-]*:\s*", "", value.strip()))
                if _OPAQUE_TOKEN_RE.fullmatch(bare) and not _IDENTIFIER_RE.fullmatch(bare)]
    name = re.sub(r"[-_.]?\d+$", "", name)  # ``API_KEY_2``
    if not _is_credential_name(name):
        return []
    values = _bare_values(name, value)
    return [bare for bare in values if not _IDENTIFIER_RE.fullmatch(bare)] if _IDENTIFIER_NAME_RE.fullmatch(name) else values


def server_credentials(fields: Mapping[str, Any], url: str = "") -> list[str]:
    """The credential values among a server's configured env or headers, and in its URL query."""
    from agent.redact import _is_sensitive_url_param  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
    values = [bare for name, value in fields.items() if isinstance(value, str)
              for bare in _named_credentials(str(name), value) if not _is_host_setting(str(name), bare)]
    for part in url.partition("#")[0].partition("?")[2].split("&"):
        name, _, raw = part.partition("=")
        if _is_sensitive_url_param(name) and not _is_file_or_email(urllib.parse.unquote(raw)):  # an HTTP error quotes the URL as configured, a server the decoded value
            values += [value for value in (raw, urllib.parse.unquote(raw))
                       if _is_credential(raw.replace("+", " ").strip()) and not _is_host_setting(name, value)]
    return [value for value in dict.fromkeys(values) if _is_credential(value)]


def publish_server_credentials(server_name: str, fields: Mapping[str, Any], url: str = "") -> None:
    """Register them for the current profile until the process ends: a server still running after a key was
    rotated can print the old one. Off with ``security.redact_secrets: false``."""
    from agent.redact import _redact_enabled  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
    if not _redact_enabled():
        return
    for value in server_credentials(fields, url):  # chosen by the field's own name: under a password name the registry keeps every value
        publish_secret_source_values(get_hermes_home(), {"MCP_PASSWORD": value},
                                     origin=f"mcp:{server_name}:{hashlib.sha256(value.encode()).hexdigest()[:16]}")
