"""Exact-value redaction of values applied from external secret sources (Bitwarden, 1Password,
command sources, ...) and of the home's own ``.env`` / ``.op.env`` values.

The shape-based passes in ``agent.redact`` cannot recognise an arbitrary vault value (a
``DATABASE_URL``, an opaque field with no vendor prefix), so ``hermes_cli.env_loader`` publishes
each home's applied values here whenever it publishes that home's snapshot, and every
``redact_sensitive_text`` caller plus the tool-result builder scrub them by exact substring. A plain
``.env`` value is just as opaque (a Hetzner token, a Supabase PAT, an app secret), and an env dump
(``env``, ``print(os.environ)``, a mock call repr carrying ``env=os.environ``) prints every one, so the
first scrub of a home reads its dotenv files itself (``DOTENV_ORIGIN``, see there).

Keyed by ``hermes_home_key`` so a multiplex gateway never scrubs profile B's output with profile
A's values (which would also confirm to B that the bytes exist), and by publisher ``origin`` so
each publisher owns its own set: the terminal tool publishes the sudo password it pipes to
``sudo -S`` (a line sudo leaves unread is printed by whatever reads stdin next), and a secret-source
re-pull never unregisters it. A publish REPLACES that origin's set: the size tracks what is applied
instead of growing with every re-pull, and nothing is evicted while it is still applied. Memory
only: never persisted or logged.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, quote_plus

logger = logging.getLogger(__name__)

REDACTED_SECRET_SOURCE_VALUE = "«redacted:secret-source»"

# A bulk source also supplies ordinary config (``AWS_REGION=eu-central-1``, ``PROJECT_DIR=/srv/app``),
# and a registered value becomes an unanchored substring scrub over every later tool result and file
# read of the profile — a masked path breaks navigation. So a value registers only when its variable
# is secret-named (the redactor's own key predicate), it has a credential shape the redactor already
# masks, or it is multi-line (keys, certificates, service-account JSON). Values under 8 characters
# never register: a short secret-named value echoed bare is left to the ``KEY=VALUE`` pattern pass.
_MIN_VALUE_CHARS = 8
# A publisher that hands over a value it KNOWS is a credential (the password the user typed for sudo)
# passes a lower floor: such passwords are often 5-7 characters, and there is no ``KEY=`` context to
# fall back on when the leftover stdin line is printed bare. Below 4 characters a value is a common
# substring (a digit run, a two-letter word) whose every occurrence in later output would be masked,
# and a 1-3 character password protects nothing once printed anyway.
MIN_KNOWN_SECRET_CHARS = 4
# The name test matches settings ABOUT credentials too (``AUTH_MODE=password``, ``AUTH_PROVIDER=localhost``,
# ``SECRET_BACKEND=bitwarden``, ``API_KEY_HEADER=Authorization``); registering those would scrub the
# word or host from every later result. Under a secret name, a single dictionary-style word or a
# lowercase hostname is configuration, not the credential (a value with a credential shape still
# registers through the shape arm). ``*PASSWORD``/``*PASSWD`` names keep any value: a passphrase is
# often exactly a lowercase word.
_PLAIN_WORD_OR_HOST_RE = re.compile(r"[A-Za-z][a-z]*|[a-z0-9-]+(?:\.[a-z0-9-]+)+")

# Line-oriented output (``env | sort``, ``grep -v key``, ``sed -n 2,4p`` of a key file) splits a PEM
# body from its armor and from the rest of the value, so only the exact line is left to recognise.
# Only a PEM-armored value contributes lines, and only lines of bare base64 material: a line of a
# service-account JSON (``"type": "service_account",``) or a short trailer would become an unanchored
# scrub of ordinary text. Body lines are 64 (PEM) or 70 (OpenSSH) chars; the last one can be ~20.
_PEM_ARMOR = "-----BEGIN "
_SECRET_LINE_RE = re.compile(r"[A-Za-z0-9+/=]{16,}")

SECRET_SOURCES_ORIGIN = "secret-sources"
# The home's own plain env files. Their values are in ``os.environ`` of every process the home
# launches (and of its managed workers, which never run the dotenv loader), so ``env``, a debug
# ``print(os.environ)`` or a failing mock assert that shows ``env=os.environ`` echoes them whole.
# ``.op.env`` holds the 1Password bootstrap token. Read lazily by the first scrub of a home and
# re-read whenever a file's stat changes, so no publisher has to run first.
DOTENV_ORIGIN = "dotenv"
_DOTENV_FILES = (".op.env", ".env")  # later wins on a shared name, as the loader layers them
_DOTENV_STAMPS: dict[str, tuple] = {}  # home key -> stat signature of _DOTENV_FILES last read
_DOTENV_LOCK = threading.RLock()


@dataclass(frozen=True)
class _Applied:
    """A publish not yet classified: the applied ``{name: value}`` map and its length floor."""
    values: dict[str, str]
    min_chars: int


# (home key, origin) -> its registered exact values, longest first; or, until a scrub first reads it,
# the applied map. Classifying imports agent.redact, which latches security.redact_secrets at import,
# and startup publishes from load_hermes_dotenv BEFORE hermes_cli/main.py bridges that setting.
_VALUES_BY_HOME: dict[tuple[str, str], tuple[str, ...] | _Applied] = {}
_LOCK = threading.Lock()


def _worth_registering(name: str, value: str, min_chars: int = _MIN_VALUE_CHARS) -> bool:
    from agent.redact import (_has_password_keyword, _is_glued_credential_env, _key_has_secret_keyword,
                              redact_credential_shapes)

    stripped = value.strip()
    if len(stripped) < min_chars:
        return False
    if "\n" in stripped or redact_credential_shapes(stripped, force=True) != stripped:
        return True
    if _has_password_keyword(name) or _is_glued_credential_env(name):  # PGPASSWORD, MYSQL_PWD, SSHPASS
        return True
    return _key_has_secret_keyword(name) and not _PLAIN_WORD_OR_HOST_RE.fullmatch(stripped)


def _pem_texts(value: str) -> list[str]:
    """Every PEM-bearing text in *value*: itself, and each string inside it when it is JSON (a
    service-account ``private_key`` carries its key as ``\\n``-escaped text, compact or pretty)."""
    texts = [value] if _PEM_ARMOR in value else []
    if _PEM_ARMOR in value and "\\n" in value:
        try:
            stack = [json.loads(value)]
        except ValueError:
            stack = [value.replace("\\n", "\n")]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, str) and _PEM_ARMOR in item:
                texts.append(item)
                # Some secret stores preserve literal \n inside the decoded JSON string.
                # A consumer replacing those escapes before printing must not expose key lines.
                if "\\n" in item:
                    texts.append(item.replace("\\r\\n", "\n").replace("\\n", "\n"))
    return texts


def _multiline_fragments(value: str) -> list[str]:
    """The joined form (what a text input or ``tr -d '\\n'`` leaves) and, for a PEM value (or a JSON
    value holding one), each body line."""
    out: list[str] = []
    if "\n" in value or "\r" in value:
        joined = value.replace("\r", "").replace("\n", "")
        if len(joined) >= _MIN_VALUE_CHARS * 2:  # ``us\neu`` -> ``useu`` would scrub ordinary words
            out.append(joined)
    for text in _pem_texts(value):
        out.extend(ln for ln in (raw.strip() for raw in text.splitlines()) if _SECRET_LINE_RE.fullmatch(ln))
    return out


def _encoded_forms(value: str) -> list[str]:
    """How a value travels inside a URL (``?token=…``, ``user:pass@``) or base64 (``Authorization:
    Basic``, a k8s secret, ``echo $X | base64``). Base64 covers the value when it starts the encoded
    text: only the whole 3-byte groups, whose chars do not depend on what follows the value."""
    forms = [quote(value, safe=""), quote_plus(value, safe="")]
    raw = value.encode("utf-8")
    whole = raw[:len(raw) - len(raw) % 3]
    if len(whole) >= _MIN_VALUE_CHARS:  # 6 bytes give 8 chars; shorter encodes as a common run
        forms += [base64.b64encode(whole).decode("ascii"), base64.urlsafe_b64encode(whole).decode("ascii")]
    return [form for form in forms if form != value]


def _exact_forms(applied: _Applied) -> tuple[str, ...]:
    exact: dict[str, None] = {}
    for name, value in applied.values.items():
        if _worth_registering(name, value, applied.min_chars):
            exact[value] = None
            exact[value.strip()] = None  # what a shell prints after word splitting / echo
            # How a tool that serialises its result as JSON (MCP, read_file of a .json) carries it.
            exact[json.dumps(value)[1:-1]] = None
            exact[json.dumps(value, ensure_ascii=False)[1:-1]] = None
            exact.update(dict.fromkeys(_encoded_forms(value.strip())))
            exact.update(dict.fromkeys(_multiline_fragments(value)))
    # Longest first, so a value that is a substring of another never shadows its superstring.
    return tuple(sorted(exact, key=len, reverse=True))


def publish_secret_source_values(hermes_home: str | Path, values: dict[str, str], *,
                                 origin: str = SECRET_SOURCES_ORIGIN, min_chars: int = _MIN_VALUE_CHARS) -> None:
    """Replace ``hermes_home``'s values from *origin* with the ones it just applied (classified by the
    first scrub that reads them, see ``_VALUES_BY_HOME``). Only a publisher whose values are known
    credentials lowers *min_chars*, to ``MIN_KNOWN_SECRET_CHARS`` at most (see there)."""
    from hermes_constants import hermes_home_key

    applied = {name: value for name, value in values.items() if isinstance(value, str)}
    key = (hermes_home_key(hermes_home), origin)
    with _LOCK:
        if applied:
            _VALUES_BY_HOME[key] = _Applied(applied, max(MIN_KNOWN_SECRET_CHARS, min_chars))
        else:  # revoked or never supplied: unregister, and keep the empty-registry fast path
            _VALUES_BY_HOME.pop(key, None)


def _registered(key: tuple[str, str]) -> tuple[str, ...]:
    entry = _VALUES_BY_HOME.get(key, ())
    while isinstance(entry, _Applied):
        exact = _exact_forms(entry)  # outside the lock: the first call imports agent.redact
        with _LOCK:
            if _VALUES_BY_HOME.get(key) is entry:  # else a newer publish landed meanwhile: classify that one
                if exact:
                    _VALUES_BY_HOME[key] = exact
                else:
                    _VALUES_BY_HOME.pop(key, None)
                return exact
            entry = _VALUES_BY_HOME.get(key, ())
    return entry


def _dotenv_stamp(home: Path) -> tuple:
    """What changes when a dotenv file is written, replaced, removed or loses its read permission."""
    stamp = []
    for name in _DOTENV_FILES:
        try:
            st = (home / name).stat()
        except FileNotFoundError:
            stamp.append(None)
        except OSError as exc:
            stamp.append(type(exc).__name__)
        else:
            stamp.append((st.st_ino, st.st_size, st.st_mtime_ns, st.st_mode, os.access(home / name, os.R_OK)))
    return tuple(stamp)


def _read_dotenv(path: Path) -> dict[str, str]:
    """``{name: value}`` of one dotenv file as the loader's tokenizer reads it (``export``, quotes,
    inline comments, CRLF and multi-line values included). ``${VAR}`` references are not values:
    the variable they name registers from its own line. Raises ``OSError`` when unreadable."""
    from dotenv.parser import parse_stream

    text = path.read_bytes().decode("utf-8-sig", errors="replace")
    values, bad = {}, []
    for binding in parse_stream(io.StringIO(text)):
        if binding.error:
            bad.append(binding.original.line)
        elif binding.key and binding.value and "${" not in binding.value:
            values[binding.key] = binding.value
    if bad:  # line numbers only: a malformed line may be half a secret
        logger.warning("%s: %d line(s) could not be parsed (lines %s); a credential on them is not "
                       "masked in tool output", path, len(bad), ", ".join(map(str, bad[:10])))
    return values


def _refresh_dotenv_values(home: str) -> None:
    """Publish the home's dotenv values under ``DOTENV_ORIGIN`` when a file changed since the last
    read. A file that turned unreadable keeps what it last published (the process env still holds
    those values) and says so; a file that never was readable registers nothing, loudly."""
    path = Path(home)
    stamp = _dotenv_stamp(path)
    # Held across the read: a concurrent first scrub waits for the values instead of seeing the new
    # stamp with nothing published yet. Reentrant: the warnings below come back through the log redactor.
    with _DOTENV_LOCK:
        if _DOTENV_STAMPS.get(home) == stamp:
            return
        _DOTENV_STAMPS[home] = stamp
        values: dict[str, str] = {}
        for name in _DOTENV_FILES:
            file = path / name
            try:
                values.update(_read_dotenv(file))
            except FileNotFoundError:
                continue
            except OSError as exc:
                logger.warning("Cannot read %s (%s): its values are not masked in tool output, logs or the "
                               "session store until it is readable again", file, type(exc).__name__)
                return
        publish_secret_source_values(home, values, origin=DOTENV_ORIGIN)


def secret_source_values(home: str) -> list[str]:
    """Every exact value registered for the home key *home*, from every origin, longest first."""
    from agent.redact import _redact_enabled

    if _redact_enabled():  # the dotenv origin honours ``security.redact_secrets``; sources do not
        _refresh_dotenv_values(home)
    if not _VALUES_BY_HOME:
        return []
    with _LOCK:
        keys = [key for key in _VALUES_BY_HOME if key[0] == home]
    values = [value for key in keys for value in _registered(key)]
    if len(keys) > 1:  # longest first across origins too
        values.sort(key=len, reverse=True)
    return values


def redact_secret_source_values(text: str) -> str:
    """Exact-substring scrub of the current profile's applied secret-source and dotenv values."""
    if not isinstance(text, str) or not text:
        return text
    from hermes_constants import hermes_home_key

    for value in secret_source_values(hermes_home_key()):
        if value in text:
            text = text.replace(value, REDACTED_SECRET_SOURCE_VALUE)
    return text
