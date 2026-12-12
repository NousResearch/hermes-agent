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
instead of growing with every re-pull, and nothing is evicted while it is still applied. The dotenv
origin is the exception: it only grows for the life of the process (see ``_HomeDotenv``). Memory
only: never persisted or logged.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import stat
import threading
from dataclasses import dataclass, field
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
# Each file registers its own entries, a name both define included: which one a process holds depends
# on the loader's layering and on what its launcher passed, and a split read can print either.
_DOTENV_FILES = (".op.env", ".env")
# Every Hermes masking marker starts so. A value holding one is an earlier scrub's output saved back,
# not a credential: registering it would mask the marker (and its encodings) in every later result.
_REDACTION_MARKER = "«redacted"
# Under a secret-like name (``SSH_KEY_PATH``, ``TLS_KEY_FILE``, ``TOKEN_DIR``) a path value is where the
# credential lives, not the credential, and an unanchored scrub of it breaks every later listing and
# read of that directory. Only these designated names and a value that IS a path (absolute, ``~``- or
# ``./``-relative, or a drive path) are exempt; a credential shape inside the path still registers.
_PATH_NAME_SUFFIXES = ("_PATH", "_FILE", "_FILENAME", "_DIR", "_DIRECTORY")
_PATH_NAMES = frozenset({"GOOGLE_APPLICATION_CREDENTIALS"})
_PATH_VALUE_RE = re.compile(r"(?:~|\.{1,2})?/[^\n]*|[A-Za-z]:[\\/][^\n]*")


@dataclass
class _HomeDotenv:
    """What this process has learned from one home's dotenv files. ``forms`` and ``names`` only grow:
    a rotated or removed value stays in ``os.environ`` of this process (the loader never unsets) and of
    every child it already started, so it stays masked until the process exits; a new process starts
    from what the files hold then. Holds classified exact forms only, never a raw ``{name: value}`` map."""
    stamp: tuple | None = None  # stat signature of _DOTENV_FILES at the last completed read
    names: set[str] = field(default_factory=set)  # every name the files ever assigned
    forms: dict[str, None] = field(default_factory=dict, repr=False)
    warned: dict[str, tuple] = field(default_factory=dict)  # file name -> (its stamp, its warning)


@dataclass(frozen=True)
class _DotenvWarning:
    """A warning to emit once the dotenv lock is released: path, error type and line numbers only, so
    no part of a value can reach a log."""
    path: str
    error: str = ""  # exception type name; empty for malformed lines
    lines: tuple[int, ...] = ()

    def emit(self) -> None:
        if self.error:
            logger.warning("Cannot read %s (%s): values it newly holds are not masked in tool output, logs or "
                           "the session store until it is readable again", self.path, self.error)
        else:
            logger.warning("%s: %d line(s) could not be parsed (lines %s); a credential on them is not masked "
                           "in tool output", self.path, len(self.lines), ", ".join(map(str, self.lines[:10])))


class _NotRegularFile(OSError):
    """A FIFO, socket or device where a dotenv file belongs: reading it could block or never end."""


_DOTENV_STATE: dict[str, _HomeDotenv] = {}  # home key -> its dotenv knowledge
# Held from the stamp through the publish, so a concurrent first scrub waits for the values instead
# of seeing the new stamp with nothing published. Nothing is logged while it is held: a handler
# formatting the record re-enters the redactor, possibly on another thread (a queue listener).
_DOTENV_LOCK = threading.RLock()


@dataclass(frozen=True)
class _Applied:
    """A publish not yet classified: the applied ``{name: value}`` map and its length floor."""
    values: dict[str, str] = field(repr=False)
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
    """How a value travels inside a URL (``?token=…``, ``user:pass@``) or base64.

    Base64 covers only an encoding whose input STARTS with the value (``echo -n $X | base64``, a k8s
    secret's ``data:`` field) and only its whole leading 3-byte groups, whose chars do not depend on
    what follows; up to two trailing bytes and the padding stay visible. A value at any other offset
    of the encoded input shifts the alignment and is not recognised: the password of an
    ``Authorization: Basic base64(user:pass)`` header, or a value base64-encoded after other text."""
    forms = [quote(value, safe=""), quote_plus(value, safe="")]
    raw = value.encode("utf-8")
    whole = raw[:len(raw) - len(raw) % 3]
    if len(whole) >= _MIN_VALUE_CHARS:  # 6 bytes give 8 chars; shorter encodes as a common run
        forms += [base64.b64encode(whole).decode("ascii"), base64.urlsafe_b64encode(whole).decode("ascii")]
    return [form for form in forms if form != value]


def _value_forms(value: str) -> list[str]:
    """Every exact form one accepted value registers."""
    return [value,
            value.strip(),  # what a shell prints after word splitting / echo
            # How a tool that serialises its result as JSON (MCP, read_file of a .json) carries it.
            json.dumps(value)[1:-1],
            json.dumps(value, ensure_ascii=False)[1:-1],
            *_encoded_forms(value.strip()),
            *_multiline_fragments(value)]


def _longest_first(forms) -> tuple[str, ...]:
    """So a value that is a substring of another never shadows its superstring."""
    return tuple(sorted(forms, key=len, reverse=True))


def _exact_forms(applied: _Applied) -> tuple[str, ...]:
    exact: dict[str, None] = {}
    for name, value in applied.values.items():
        if _worth_registering(name, value, applied.min_chars):
            exact.update(dict.fromkeys(_value_forms(value)))
    return _longest_first(exact)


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


def _read_dotenv_text(path: Path) -> str:
    """The file decoded as the loader decodes it (``utf-8-sig``, else latin-1). Opened non-blocking and
    refused unless it is a regular file, so a FIFO or device at the path cannot hang the scrub."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _NotRegularFile(f"{path} is not a regular file")
        with open(fd, "rb", closefd=False) as fh:
            raw = fh.read()
    finally:
        os.close(fd)
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.removeprefix(b"\xef\xbb\xbf").decode("latin-1")


def _read_dotenv(path: Path) -> tuple[list[tuple[str, str]], tuple[int, ...]]:
    """``(name, value)`` assignments of one dotenv file as the loader's tokenizer reads it (``export``,
    quotes, inline comments, CRLF and multi-line values included), and the line numbers it could not
    parse; the valid lines around a malformed one still count. ``${VAR}`` references are not values:
    the variable they name registers from its own line. Raises ``OSError`` when unreadable."""
    from dotenv.parser import parse_stream

    entries, bad = [], []
    for binding in parse_stream(io.StringIO(_read_dotenv_text(path))):
        if binding.error:
            bad.append(binding.original.line)
        elif binding.key and binding.value and "${" not in binding.value:
            entries.append((binding.key, binding.value))
    return entries, tuple(bad)


def _is_path_setting(name: str, stripped: str) -> bool:
    upper = name.upper()
    return ((upper in _PATH_NAMES or upper.endswith(_PATH_NAME_SUFFIXES))
            and _PATH_VALUE_RE.fullmatch(stripped) is not None)


def _dotenv_worth_registering(name: str, value: str) -> bool:
    """``_worth_registering`` for a dotenv value, minus earlier redaction output and path settings."""
    if _REDACTION_MARKER in value:
        return False
    stripped = value.strip()
    if _is_path_setting(name, stripped):
        from agent.redact import redact_credential_shapes

        return redact_credential_shapes(stripped, force=True) != stripped
    return _worth_registering(name, value)


def _newline_variants(value: str) -> list[str]:
    """A multi-line value as the file holds it and with its line breaks as LF and as CRLF: the loader
    keeps a CRLF file's ``\\r\\n`` inside a quoted value, and a dump, a terminal or a text-mode read may
    print it with either."""
    if "\n" not in value:
        return [value]
    lf = value.replace("\r\n", "\n")
    return list(dict.fromkeys((value, lf, lf.replace("\n", "\r\n"))))


def _dotenv_forms(name: str, value: str) -> list[str]:
    if not _dotenv_worth_registering(name, value):
        return []
    return [form for variant in _newline_variants(value) for form in _value_forms(variant)]


def _is_process_home(home: str) -> bool:
    """Whether *home* is the profile this process was launched for (pinned, else ``HERMES_HOME``): only
    its values are in ``os.environ``. Never ``get_hermes_home()``, which follows a scoped override."""
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key

    return hermes_home_key(get_routing_process_hermes_home()) == home


def _read_dotenv_file(state: _HomeDotenv, file: Path, file_stamp, entries: list) -> _DotenvWarning | None:
    """Add *file*'s entries to *entries*; return its warning unless already given for this file stamp.
    A missing or unreadable file adds nothing, and what it registered before stays registered."""
    warning = None
    try:
        found, bad = _read_dotenv(file)
    except FileNotFoundError:
        found, bad = [], ()
    except OSError as exc:
        found, bad, warning = [], (), _DotenvWarning(str(file), type(exc).__name__)
    entries.extend(found)
    if bad:  # line numbers only: a malformed line may be half a secret
        warning = _DotenvWarning(str(file), lines=bad)
    if warning is None:
        state.warned.pop(file.name, None)  # recovered: the next failure warns again
        return None
    if state.warned.get(file.name) == (file_stamp, warning):
        return None
    state.warned[file.name] = (file_stamp, warning)
    return warning


def _absorb_dotenv(home: str, state: _HomeDotenv, stamp: tuple) -> list[_DotenvWarning]:
    """Read the home's files into *state* and publish the grown form set. Caller holds the lock."""
    entries: list[tuple[str, str]] = []
    warnings = [warning for name, file_stamp in zip(_DOTENV_FILES, stamp)
                if (warning := _read_dotenv_file(state, Path(home) / name, file_stamp, entries)) is not None]
    state.names.update(name for name, _value in entries)
    if _is_process_home(home):
        # A worker inherits the env its parent loaded, which may predate an edit of the file: the value
        # it holds under a dotenv name is masked too. A name already gone from the files when this
        # process first reads them supplies no provenance, so its inherited value is not masked.
        entries.extend((name, value) for name in sorted(state.names) if (value := os.environ.get(name)))
    for name, value in entries:
        state.forms.update(dict.fromkeys(_dotenv_forms(name, value)))
    if state.forms:
        with _LOCK:
            _VALUES_BY_HOME[(home, DOTENV_ORIGIN)] = _longest_first(state.forms)
    return warnings


def _refresh_dotenv_values(home: str) -> None:
    """Publish the home's dotenv values under ``DOTENV_ORIGIN`` when a file changed since the last
    read. The stamp is taken under the lock and recorded only after the publish, so an older
    observation never overwrites a newer one and no scrub sees the stamp without the values. Warnings
    are emitted after the lock is released (see ``_DOTENV_LOCK``)."""
    with _DOTENV_LOCK:
        state = _DOTENV_STATE.setdefault(home, _HomeDotenv())
        stamp = _dotenv_stamp(Path(home))
        if state.stamp == stamp:
            return
        warnings = _absorb_dotenv(home, state, stamp)
        state.stamp = stamp
    for warning in warnings:
        warning.emit()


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
