"""Exact-value redaction of credentials held in credential files on disk.

``agent.redact.redact_sensitive_text`` works pattern-based (``KEY=value`` with a
secret-looking name, ``user:pass@`` in URLs, known vendor prefixes). A token that
stands BARE in the text — a ``declare -x GITEA_TOKEN="…"`` line from a shell env
dump, or a value that ``sed -n 's/^X=//p' .env`` prints alone — matches no
pattern and stayed in cleartext in runtime artifacts (logs, state.db,
attachments, spillover files, shell snapshots).

This module closes that gap through the existing exact-value registry: it reads
the real values from credential files on disk (Hermes profile ``.env`` files and
``auth.json``, ``~/.netrc``, ``~/.pgpass``, ``~/.git-credentials``, ``~/.ssh``
private keys, ``~/.aws`` / ``~/.kube`` / ``~/.docker`` / ``~/.config/gh``, project
``.env`` files) and publishes them via
``agent.redact_secret_sources.publish_secret_source_values`` (origin
``credential-files``). Every ``redact_sensitive_text`` caller therefore scrubs
them without new call sites.

Settings (``config.yaml``):
  security:
    redact_secret_files: true      # default on; false = external secret sources only
    secret_file_patterns: []       # extra globs (~ and ** allowed), or "regex:<pattern>"

The files themselves are untouched: the shell can still run
``grep … .env | sed … | script``; only the text that reaches the model or a
durable store carries the placeholder instead of the value.

Properties:
* In-process, no shell calls. Values are cached for 30 s.
* Values are never logged, printed or put into an exception.
* A failed load (permissions, broken file) leaves the text unchanged — this
  module must never abort a run.
"""

from __future__ import annotations

import glob
import json as _json
import os
import re
import sys
import threading
import time
from pathlib import Path


ORIGIN = "credential-files"
PLACEHOLDER = "«redacted:secret-source»"

_CACHE_TTL_S = 30.0
_MAX_FILE_BYTES = 1 << 20   # credential files are small; larger = not a candidate
_MAX_FILES = 500
# Upstream floor (agent.redact_secret_sources._MIN_VALUE_CHARS): shorter values would
# scrub ordinary text as unanchored substrings.
_MIN_VALUE_CHARS = 8

_ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
_KV_LINE = re.compile(r"^\s*[\"']?([A-Za-z0-9_.\-]+)[\"']?\s*[:=]\s*(.+?)\s*$")
_NETRC_PASSWORD = re.compile(r"(?:^|\s)password\s+(\S+)")
_URI_PASSWORD = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^:@/\s]+:([^@\s]+)@")
_PEM_BLOCK = re.compile(
    r"-----BEGIN [A-Z0-9 ]*(?:PRIVATE KEY|SECRET KEY)[A-Z0-9 ]*-----"
    r".*?-----END [A-Z0-9 ]*(?:PRIVATE KEY|SECRET KEY)[A-Z0-9 ]*-----",
    re.DOTALL,
)

_cfg_lock = threading.Lock()
_cfg_cache: dict = {"at": 0.0, "key": None, "value": (True, [])}

_lock = threading.Lock()
_state: dict = {"at": 0.0, "key": "", "values": (), "prefixes": frozenset(), "max_len": 0}


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def _settings() -> tuple[bool, list[str]]:
    """``(enabled, patterns)`` aus ``security.redact_secret_files`` / ``security.secret_file_patterns``."""
    key = str(os.environ.get("HERMES_HOME", ""))
    now = time.monotonic()
    with _cfg_lock:
        hit = _cfg_cache
        if hit["key"] == key and now - hit["at"] < 5.0:
            return hit["value"]
    enabled, patterns = True, []
    try:
        from hermes_cli.config import cfg_get, load_config_readonly

        cfg = load_config_readonly()
        raw = cfg_get(cfg, "security", "redact_secret_files")
        if raw is not None:
            if isinstance(raw, str):
                enabled = raw.strip().lower() not in {"0", "false", "no", "off"}
            else:
                enabled = bool(raw)
        pats = cfg_get(cfg, "security", "secret_file_patterns") or []
        if isinstance(pats, (list, tuple)):
            patterns = [str(p).strip() for p in pats if str(p or "").strip()]
    except Exception:  # config must never break a redaction path
        pass
    value = (enabled, patterns)
    with _cfg_lock:
        _cfg_cache.update({"at": now, "key": key, "value": value})
    return value


# ---------------------------------------------------------------------------
# Candidate files
# ---------------------------------------------------------------------------

def _user_home() -> Path:
    return Path(os.path.expanduser("~"))


def _hermes_home() -> Path:
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME") or (_user_home() / ".hermes"))


def _hermes_homes() -> list[Path]:
    """Active home, root home and every ``profiles/*`` home."""
    homes: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        try:
            real = os.path.realpath(str(path))
        except OSError:
            return
        if real not in seen and os.path.isdir(real):
            seen.add(real)
            homes.append(Path(real))

    try:
        from hermes_constants import get_default_hermes_root
        root = Path(get_default_hermes_root())
    except Exception:
        root = Path(os.environ.get("HERMES_HOME") or (_user_home() / ".hermes"))
    add(_hermes_home())
    add(root)
    try:
        for child in sorted((root / "profiles").iterdir()):
            add(child)
    except OSError:
        pass
    return homes


def _credential_names() -> tuple[tuple[str, ...], tuple[str, ...]]:
    try:
        from agent.file_safety import HOME_CREDENTIAL_DIRS, HOME_CREDENTIAL_FILES
        return tuple(HOME_CREDENTIAL_FILES), tuple(HOME_CREDENTIAL_DIRS)
    except Exception:
        return ((".netrc", "_netrc", ".pgpass", ".npmrc", ".pypirc", ".git-credentials"),
                (".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure", ".codex",
                 ".config/gh", ".config/gcloud"))


def _candidate_files(patterns: list[str]) -> list[Path]:
    """Builtin-Kredentialdateien + konfigurierte Globs/Regexe (dedupliziert, groessenbegrenzt)."""
    files: list[Path] = []
    seen: set[str] = set()

    def add(candidate) -> None:
        if len(files) >= _MAX_FILES:
            return
        try:
            path = Path(candidate)
            if not path.is_file():
                return
            real = str(path.resolve())
            if real in seen:
                return
            if path.stat().st_size > _MAX_FILE_BYTES:
                return
        except OSError:
            return
        seen.add(real)
        files.append(path)

    try:
        from agent.file_safety import is_credential_name, is_project_env_basename
        from hermes_cli.home_data_layout import HOME_ENV_FILES
    except Exception:
        HOME_ENV_FILES = (".env", ".op.env")

        def is_credential_name(name: str) -> bool:
            return name.startswith(".env") or name == ".envrc"

        def is_project_env_basename(name: str) -> bool:
            return name in {".env", ".env.local", ".env.development", ".env.production",
                            ".env.test", ".env.staging", ".envrc"}

    # Hermes homes: .env / .op.env and auth.json (OAuth tokens).
    for home in _hermes_homes():
        for name in (*HOME_ENV_FILES, "auth.json"):
            add(home / name)

    # User home: single files + files inside the credential directories.
    user_home = _user_home()
    cred_files, cred_dirs = _credential_names()
    regexes = [re.compile(pat[len("regex:"):]) for pat in patterns
               if pat.startswith("regex:") and len(pat) > len("regex:")]
    for name in cred_files:
        add(user_home / name)
    for rel in cred_dirs:
        directory = user_home / rel
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_file():
                continue
            name = entry.name
            if (is_credential_name(name)
                    or name in {"config", "credentials", "hosts.yml", "config.json"}
                    or any(rx.search(str(entry)) for rx in regexes)):
                add(entry)

    # Project-local .env neighbours in the working directory (same set as the read guard).
    for base in {Path(os.getcwd()), Path(os.environ.get("TERMINAL_CWD") or os.getcwd())}:
        try:
            entries = sorted(base.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_file() and is_project_env_basename(entry.name):
                add(entry)

    # Extra globs from security.secret_file_patterns (~ and ** allowed).
    for pat in patterns:
        if pat.startswith("regex:") or len(pat) <= 1 or pat.startswith("!"):
            continue
        for match in glob.glob(os.path.expanduser(pat), recursive=True):
            add(match)
    return files


# ---------------------------------------------------------------------------
# Parsers: file -> (name, value) pairs. Values only — never logs or errors.
# ---------------------------------------------------------------------------

def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _strip_inline_comment(value: str) -> str:
    if value[:1] in ("'", '"'):
        return value
    if " #" in value:
        return value.split(" #", 1)[0].rstrip()
    return value


def _pgpass_fields(line: str) -> list[str]:
    fields: list[str] = []
    current: list[str] = []
    escaped = False
    for char in line:
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == ":":
            fields.append("".join(current))
            current = []
        else:
            current.append(char)
    fields.append("".join(current))
    return fields


def _walk_json_strings(node, key: str = ""):
    if isinstance(node, dict):
        for name, value in node.items():
            yield from _walk_json_strings(value, str(name))
    elif isinstance(node, list):
        for item in node:
            yield from _walk_json_strings(item, key)
    elif isinstance(node, str):
        yield (key or "json"), node


def _plain_value_ok(value: str) -> bool:
    """Line values: no whitespace (otherwise they are descriptions/sentences)."""
    return bool(value) and not any(ch.isspace() for ch in value)


def _pairs_from_file(path: Path) -> list[tuple[str, str]]:
    name = path.name.casefold()
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    if b"\x00" in raw:
        return []  # Binaerdatei (gcloud credentials.db & Co.)
    text = raw.decode("utf-8", errors="replace")

    pairs: list[tuple[str, str]] = []
    if name in {".netrc", "_netrc"}:
        for match in _NETRC_PASSWORD.finditer(text):
            pairs.append(("netrc_password", match.group(1)))
        return pairs
    if name == ".pgpass":
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = _pgpass_fields(stripped)
            if len(fields) >= 5:
                pairs.append(("pgpass_password", fields[-1]))
        return pairs

    for match in _URI_PASSWORD.finditer(text):
        pairs.append(("url_password", match.group(1)))
    for match in _PEM_BLOCK.finditer(text):
        pairs.append(("private_key", match.group(0)))

    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            document = _json.loads(text)
        except ValueError:
            document = None
        if document is not None:
            pairs.extend(_walk_json_strings(document))
            return pairs

    for line in text.splitlines():
        if len(line) > 2048:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";", "[", "- ")):
            continue
        match = _ENV_LINE.match(stripped)
        if match:
            value = _strip_quotes(_strip_inline_comment(match.group(2)))
            if _plain_value_ok(value):
                pairs.append((match.group(1), value))
            continue
        match = _KV_LINE.match(stripped)
        if match:
            value = _strip_quotes(match.group(2))
            if _plain_value_ok(value):
                pairs.append((match.group(1), value))
    return pairs


# ---------------------------------------------------------------------------
# Loading + publishing into the exact-value registry
# ---------------------------------------------------------------------------

def _home_key() -> str:
    try:
        from hermes_constants import hermes_home_key
        return hermes_home_key()
    except Exception:
        return str(os.environ.get("HERMES_HOME", ""))


def _publish(collected: dict[str, str]) -> None:
    try:
        from agent.redact_secret_sources import publish_secret_source_values
        publish_secret_source_values(_hermes_home(), collected, origin=ORIGIN)
    except Exception:  # Registry darf einen Lauf nie abbrechen
        pass


def _ensure_loaded(force: bool = False) -> tuple:
    """Read the values when needed (30 s TTL) and publish them into the registry."""
    now = time.monotonic()
    key = _home_key()
    if (not force and _state["at"] and _state["key"] == key
            and now - _state["at"] < _CACHE_TTL_S):
        return _state["values"]
    with _lock:
        if (not force and _state["at"] and _state["key"] == key
                and time.monotonic() - _state["at"] < _CACHE_TTL_S):
            return _state["values"]
        enabled, patterns = _settings()
        collected: dict[str, str] = {}
        values: list[str] = []
        if enabled:
            for path in _candidate_files(patterns):
                for name, value in _pairs_from_file(path):
                    value = value.strip()
                    if len(value) < _MIN_VALUE_CHARS or value[0] in ("$", "<", "«"):
                        continue
                    base, index = name or "credential", 1
                    while base in collected:
                        index += 1
                        base = f"{name}_{index}"
                    collected[base] = value
                    values.append(value)
        _publish(collected)
        unique = tuple(sorted(set(values), key=len, reverse=True))
        prefixes: set[str] = set()
        for value in unique:
            for position in range(1, len(value)):
                prefixes.add(value[:position])
        _state.update({
            "at": time.monotonic(), "key": key, "values": unique,
            "prefixes": frozenset(prefixes), "max_len": max((len(v) for v in unique), default=0),
        })
        return unique


def credential_values() -> tuple:
    """Every known credential-file value, longest first."""
    return _ensure_loaded()


def forget_credential_values() -> None:
    """Drop the cache and unregister this origin's registry values (rotation/tests)."""
    with _lock:
        _state.update({"at": 0.0, "key": "", "values": (), "prefixes": frozenset(), "max_len": 0})
    with _cfg_lock:
        _cfg_cache["at"] = 0.0
    _publish({})


def hold_suffix_length(text: str) -> int:
    """Length of the longest suffix of *text* that is a (partial) prefix of a value.

    A value can arrive split across two writes — the pipe drain reads in 4096-byte
    pieces, a writer can interrupt mid-value. Neither piece contains the complete
    value then; both are individually unrecognisable. Callers hold this suffix back
    and scrub it together with the next piece.
    """
    if not text or not isinstance(text, str):
        return 0
    _ensure_loaded()
    values = _state["values"]
    if not values:
        return 0
    limit = _state["max_len"]
    if limit <= 1:
        return 0
    prefixes = _state["prefixes"]
    start = max(0, len(text) - limit + 1)
    for index in range(start, len(text)):
        if text[index:] in prefixes:
            return len(text) - index
    return 0


def contains_credential_value(text: str) -> bool:
    """True when *text* contains a known credential-file value (the value is never printed)."""
    if not text or not isinstance(text, str):
        return False
    return any(value in text for value in _ensure_loaded())


def redact_credential_values(text):
    """Replace exact credential-file values in *text* with the registry placeholder.

    Non-strings are returned unchanged (the caller decides).
    """
    if not isinstance(text, str) or not text:
        return text
    _ensure_loaded()
    try:
        from agent.redact_secret_sources import redact_secret_source_values
        return redact_secret_source_values(text)
    except Exception:
        for value in credential_values():
            if value in text:
                text = text.replace(value, PLACEHOLDER)
        return text


def redact_credential_bytes(data):
    """Byte-stream variant for file write paths (attachments).

    Contract: bytes/bytearray in -> bytes out. When nothing was replaced (or the
    payload is not valid UTF-8), **the same object** comes back unchanged. Binary
    data stays untouched — only text is redacted.

    The unchanged path used to fall through to the return value of
    ``redact_credential_values`` — a **str**. ``Path.write_bytes`` then fails deep
    inside ``pathlib`` (``TypeError: memoryview: a bytes-like object is required,
    not 'str'``) and text attachments could not be stored at all (binaries went
    through because their ``decode`` fails). The return type is the interface here.
    """
    if not isinstance(data, (bytes, bytearray)):
        return data
    try:
        text = bytes(data).decode("utf-8")
    except UnicodeDecodeError:
        return data
    redacted = redact_credential_values(text)
    if redacted == text:
        return data
    return redacted.encode("utf-8")


# ---------------------------------------------------------------------------
# stdout wrapper: board worker logs are teed raw into the log file
# (``hermes_cli/kanban_db_dispatch.py::_open_worker_log``). The worker therefore
# redacts its own stdout/stderr before the text reaches fd 1.
# ---------------------------------------------------------------------------


class RedactingStream:
    """File-object wrapper: redacts on write and holds back only a partial suffix.

    A credential value can arrive split across two ``write()`` calls. So the longest
    suffix that is a prefix of a known value is buffered and released only on the next
    write (or ``flush()``). Everything else goes out immediately — the live output
    stays live.
    """

    def __init__(self, stream):
        self._stream = stream
        self._pending = ""

    def write(self, text):
        if not isinstance(text, str):
            return self._stream.write(text)
        data = self._pending + text
        self._pending = ""
        if not data:
            return 0
        hold = 0 if data.endswith("\n") else hold_suffix_length(data)
        if hold:
            self._pending = data[len(data) - hold:]
            data = data[:len(data) - hold]
        if data:
            return self._stream.write(redact_credential_values(data))
        return 0

    def flush(self):
        if self._pending:
            pending, self._pending = self._pending, ""
            self._stream.write(redact_credential_values(pending))
        return self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def install_stdout_redaction() -> bool:
    """Route the current process's stdout/stderr through the redactor.

    Installed by ``hermes_cli/main.py`` when the dispatcher started the worker with
    ``HERMES_REDACT_STDOUT=1`` (board worker log). Idempotent, and fails quietly: a
    broken wrapper must never cost a worker run.
    """
    if os.environ.get("HERMES_REDACT_STDOUT") not in {"1", "true", "yes", "on"}:
        return False
    try:
        if not isinstance(sys.stdout, RedactingStream):
            sys.stdout = RedactingStream(sys.stdout)
        if not isinstance(sys.stderr, RedactingStream):
            sys.stderr = RedactingStream(sys.stderr)
        return True
    except Exception:  # pragma: no cover — the wrapper is convenience, not a gate
        return False
