"""Collect file credentials at profile load, never from a formatter or a drain thread."""

from __future__ import annotations

import json
import os
import re
import shlex
import stat
from fnmatch import fnmatchcase
from pathlib import Path
from urllib.parse import unquote

from agent import redact_secret_sources as registry

_MAX_BYTES = 1 << 20
_MAX_TOTAL = 4 << 20
_MAX_FILES = 128
_MAX_ENTRIES = 4096
# Match credential fields, not settings about them (token limits, endpoints, paths, etc.).
_FIELD = re.compile(
    r"(?:^|_)(?:password|passwd|passphrase|secret|token|api_key|access_key|private_key|auth_token|credentials?)$"
)
_PUBLIC = re.compile(r"(?:^|_)(?:public|pub|certificate|fingerprint|example|sample|publishable)(?:_|$)")
_ARMOR = re.compile(r"-----BEGIN ([A-Z0-9 ]+)-----|-----END ([A-Z0-9 ]+)-----")
_PRIVATE = re.compile(r"(?:[A-Z0-9]+ )*(?:PRIVATE|SECRET) KEY(?: BLOCK)?")
_URL = re.compile(r"[a-zA-Z][a-zA-Z0-9.+-]*://[^:@/\s]+:([^@/\s]+)@")
_ASSIGNMENT = re.compile(r"(?:-\s+)?(?:[^=\s]+:)?([\w.-]+)\s*[:=]\s*(.+)")


def redact_file_text(text):
    """Only this origin at storage boundaries; unrelated registry policies stay unchanged."""
    if not isinstance(text, str) or not text:
        return text
    from hermes_constants import hermes_home_key

    for value in registry.file_values(hermes_home_key()):
        if value in text:
            text = registry.replace_exact(text, value, registry.REDACTED_SECRET_SOURCE_VALUE)
    return text


def _payload(value, *, arguments=False):
    if isinstance(value, list):
        return [_payload(v, arguments=arguments) for v in value]
    if isinstance(value, dict):
        return {k: _payload(v, arguments=arguments) if arguments or k in {"text", "content", "output", "input_text"}
                else v for k, v in value.items()}
    return redact_file_text(value)


def _arguments(value):
    if not isinstance(value, str):
        return _payload(value, arguments=True)
    try:
        parsed = json.loads(value)
    except (ValueError, RecursionError):
        return redact_file_text(value)
    clean = _payload(parsed, arguments=True)
    return value if clean == parsed else json.dumps(clean)


def _call(call):
    if not isinstance(call, dict):
        return call
    updated = dict(call)
    if isinstance(call.get("function"), dict):
        updated["function"] = _call(call["function"])
    if "arguments" in call:
        updated["arguments"] = _arguments(call["arguments"])
    return updated


def message_for_storage(msg, calls):
    """Transform only text and argument payloads, never the serialized tool envelope."""
    from hermes_constants import hermes_home_key

    if not registry.file_values(hermes_home_key()):
        return msg, calls
    clean = dict(msg)
    for key in ("content", "api_content", "reasoning", "reasoning_content"):
        if key in msg:
            clean[key] = _payload(msg[key])
    return clean, [_call(c) for c in calls] if isinstance(calls, list) else calls


def check_attachment(data: bytes, error=ValueError) -> None:
    """Reject a matching upload without mutating the original or disclosing the match."""
    from hermes_constants import hermes_home_key

    if registry.file_values(hermes_home_key()):
        text = data.decode("utf-8", errors="surrogateescape")
        if redact_file_text(text) != text:
            raise error("Attachment contains a registered credential. Submit a separate redacted copy instead.")


def _blocks(text):
    label = None
    start = None
    for marker in _ARMOR.finditer(text):
        if marker[1]:
            label = marker[1]
            start = marker.start() if _PRIVATE.fullmatch(label) else None
        else:
            if start is not None and marker[2] == label:
                yield text[start:marker.end()]
            start = None


def _field_values(key, value):
    if not isinstance(value, str) or not value or value.startswith(("${", "«redacted:", "<")):
        return
    if "-----BEGIN " in value:
        yield from _blocks(value)
        return
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower().replace("-", "_").strip("_")
    if _PUBLIC.search(name):
        return
    for match in _URL.finditer(value):
        yield match[1]
        yield unquote(match[1])
    if _FIELD.search(name) or name in {"pgpassword", "mysql_pwd", "sshpass", "auth", "authtoken", "password"}:
        yield value


def _json_values(document):
    stack = [("", document)]
    while stack:
        name, item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.items())
        elif isinstance(item, list):
            stack.extend((name, v) for v in item)
        else:
            yield from _field_values(name, item)


def parse_file_values(path: Path, text: str):
    name = path.name.lower()
    if name in {".netrc", "_netrc"}:
        lexer = shlex.shlex(text, posix=True)
        lexer.whitespace_split = True
        for token in lexer:
            if token in {"password", "passwd"}:
                yield next(lexer, "")
            elif token in {"machine", "login", "account"}:
                next(lexer, "")
        return
    if name == ".pgpass":
        for line in text.splitlines():
            if line and not line.startswith("#"):
                fields = re.findall(r"(?:\\.|[^:\\])+|:", line)
                if fields.count(":") == 4 and fields[-1] != ":":
                    yield re.sub(r"\\(.)", r"\1", fields[-1])
        return
    if name.endswith(".json") or text.lstrip().startswith("{"):
        yield from _json_values(json.loads(text))
        return
    if name.startswith(".env") or name.endswith(".env"):
        from hermes_cli.dotenv_parser import parse_dotenv_text

        for key, value in parse_dotenv_text(text):
            yield from _field_values(key, value)
        return
    yield from _blocks(text)
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if _URL.match(line):
            yield from _field_values("url", line)
        elif match := _ASSIGNMENT.fullmatch(line):
            yield from _field_values(match[1], match[2].split(" #", 1)[0].strip().strip("'\""))
        elif "://" in line:
            yield from _field_values("url", line)


def _paths(home, patterns):
    yield from (home / name for name in (".env", ".op.env", "auth.json"))
    if not isinstance(patterns, list):
        return
    # Only the basename may be a glob. Never walk a directory tree or consult the process cwd.
    remaining = _MAX_ENTRIES
    for pattern in patterns[:_MAX_FILES]:
        if not isinstance(pattern, str) or not pattern or "\0" in pattern or "**" in pattern:
            continue
        path = Path.home() / pattern[2:] if pattern.startswith("~/") else Path(pattern)
        if not path.is_absolute():
            continue
        if not any(ch in path.name for ch in "*?["):
            yield path
            continue
        try:
            with os.scandir(path.parent) as entries:
                for entry in entries:
                    if not remaining:
                        break
                    remaining -= 1
                    if fnmatchcase(entry.name, path.name):
                        yield Path(entry.path)
        except OSError:
            continue


def read_credential_file(path: Path, limit: int) -> bytes:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        return b""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            return b""
        return handle.read(limit + 1)


def file_policy(home: Path, *, launch: bool = False) -> tuple[bool, list[str]]:
    """Read the same profile policy for initial collection and local workspace discovery."""
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.profile_env import load_env_file

    config = load_user_config_effective(home / "config.yaml", backup=False)
    security = config.get("security")
    security = security if isinstance(security, dict) else {}
    default = security.get("redact_secrets", True)
    if launch:
        default = os.environ.get("HERMES_REDACT_SECRETS", default)
    enabled = load_env_file(home / ".env").get("HERMES_REDACT_SECRETS", default)
    patterns = security.get("secret_file_patterns")
    return str(enabled).lower() not in {"0", "false", "no", "off"}, patterns if isinstance(patterns, list) else []


def collect(home: Path, *, launch: bool = False) -> set[str]:
    """Collect one profile without importing agent.redact before the CLI policy bridge."""
    enabled, patterns = file_policy(home, launch=launch)
    values: set[str] = set()
    if enabled:
        seen: set[Path] = set()
        budget = _MAX_TOTAL
        for path in _paths(home, patterns):
            if len(seen) >= _MAX_FILES or budget <= 0:
                break
            if path in seen:
                continue
            seen.add(path)
            try:
                raw = read_credential_file(path, min(_MAX_BYTES, budget))
                budget -= len(raw)
                if not raw or len(raw) > _MAX_BYTES or budget < 0 or b"\0" in raw:
                    continue
                for value in parse_file_values(path, raw.decode("utf-8-sig")):
                    if len(value.strip()) >= 8:
                        values.add(value)
                    if len(values) >= _MAX_ENTRIES:
                        break
            except (OSError, ValueError, RecursionError):
                continue
            if len(values) >= _MAX_ENTRIES:
                break
    return values
