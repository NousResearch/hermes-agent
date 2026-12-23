"""Physical-line config edits, startup repair and lossless 0.23.5+ binding removal."""

import codecs
import re
from io import StringIO

from ..envfile import decode_input
from ..release_data import literal
from . import Image, Platform, Stream, since


def profile(target: str, default: bytes | None = None, *, platform: Platform) -> Image:
    """Missing named profile only. Through 0.22.5 an existing root .env wins over the seed."""
    if default is not None and not since(target, "0.22.6"):
        return Stream.COPY.image(platform, default, 0o600)
    return Stream.ENV.image(platform, literal(target, "_PLACEHOLDER_ENV"), 0o600)


# Copied from hermes-agent v1.0.2 hermes_cli/config.py:2225-2259; changes: reuse byte decoder, no I/O.
def _lines(original, startup=False):
    text, force = decode_input(original, repair=startup)
    before = StringIO(text, newline=None).readlines()
    result = []
    for line in before:
        body = line.rstrip("\r\n")
        if startup:
            body = body.replace("\0", "")
        stripped = body.strip()
        result.append((body if not stripped or stripped.startswith("#") else stripped) + "\n")
    return result, force or result != before


def sanitize(
    target: str, original: bytes, *, platform: Platform, startup=False, startup_mode: int = 0o600,
) -> Image | None:
    try:
        lines, changed = _lines(original, startup)
    except UnicodeError:
        return None
    mode = startup_mode if startup else 0o600
    return Stream.ENV.image(platform, "".join(lines), mode) if changed else None


# Copied from hermes-agent v1.0.2 hermes_cli/config.py:2334-2364; changes: include old matching rules.
def _quote(value):
    if not any(c.isspace() or c in '''#'"''' for c in value):
        return value
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _defines(target, line, key, windows):
    name, sep, _ = line.strip().removeprefix("export ").lstrip().partition("=")
    if since(target, "0.21.0"):
        name = name.strip()
    if windows and since(target, "0.20.6"):
        name, key = name.upper(), key.upper()
    return bool(sep) and name == key


# Span-only implementation of python-dotenv 1.2.4 parser.py:18-32,145-191. Do not decode values:
# a newline inside a quoted string is not a new assignment, even if it looks exactly like one.
_HEAD = re.compile(r"\s*(?:export[^\S\r\n]+)?")
_NAME = re.compile(r"'([^']+)'|(?!')[^=#\s]+")
_SPACE = re.compile(r"[^\S\r\n]*")
_VALUE = re.compile(r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?!["'])[^\r\n]*""", re.DOTALL)
_END = re.compile(r"[^\S\r\n]*(?:#[^\r\n]*)?(?:\r\n|\r|\n|\Z)")
_ERROR = re.compile(r"[^\r\n]*(?:\r|\n)?")


def _bindings(text):
    pos = 0
    while pos < len(text):
        start = pos
        pos = _HEAD.match(text, pos).end()
        key = None
        name = _NAME.match(text, pos)
        if name:
            key = name[1] or name[0]
            pos = _SPACE.match(text, name.end()).end()
            if text.startswith("=", pos):
                pos = _SPACE.match(text, pos + 1).end()
                if value := _VALUE.match(text, pos):
                    pos = value.end()
                else:
                    key = None
        if end := _END.match(text, pos):
            pos = end.end()
        else:
            key = None
            pos = _ERROR.match(text, pos).end()
        yield key, text[start:pos]


# Copied from hermes-agent v1.0.2 hermes_cli/env_loader.py:886-913; changes: consume spans, preserve bytes.
def _whole(original, key, mode, *, platform: Platform):
    raw = original.removeprefix(codecs.BOM_UTF8)
    assignments = [(k, s) for k, s in _bindings(raw.decode("latin-1")) if k is not None]
    special = any(
        "\n" in s.strip() or (k == key and s.strip().removeprefix("export").lstrip().startswith("'"))
        for k, s in assignments
    )
    if not special:
        return False, None
    try:
        text = raw.decode()
    except UnicodeDecodeError:
        if any(k == key for k, _ in assignments):
            raise
        return True, None
    kept = ["\ufeff"] if raw != original else []
    found = False
    for name, span in _bindings(text):
        if name == key:
            lead = span[: len(span) - len(span.lstrip())]
            kept.append(lead[: lead.rfind("\n") + 1])
            found = True
        else:
            kept.append(span)
    return True, Stream.BINDINGS.image(platform, "".join(kept), mode) if found else None


# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:3886-3888; changes: inline ASCII filter.
# Copied from hermes-agent v0.23.6 hermes_cli/config_credential_values.py:228-257; changes: inject metadata.
def _normalize(target, key, value, registered_secret):
    if not since(target, "0.23.6"):
        return value.replace("\n", "").replace("\r", "").encode("ascii", errors="ignore").decode()
    credential = registered_secret or key.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET"))
    return "".join(
        c
        for c in value
        if (c >= " " or (c == "\t" and not credential))
        and c not in "\x7f\x85\u2028\u2029"
        and (not credential or c.isascii())
    )


def edit(
    target: str,
    original: bytes,
    key: str,
    value: str | None,
    *,
    platform: Platform,
    old=0o600,
    registered_secret=False,
) -> Image | None:
    """Set a validated value (empty for rung 13), or remove with None. Pass password metadata for secrets."""
    if value is not None:
        value = _normalize(target, key, value, registered_secret)
    if value is None and since(target, "0.23.5"):
        special, result = _whole(original, key, old, platform=platform)
        if special:
            return result
    lines, _ = _lines(original)
    matches = [i for i, line in enumerate(lines) if _defines(target, line, key, platform.fold_env_keys)]
    if value is None:
        if not matches:
            return None
        for i in reversed(matches):
            del lines[i]
    else:
        index = matches[0] if matches else len(lines)
        lines[index : index + 1] = [f"{key}={_quote(value)}\n"]
    return Stream.ENV.image(platform, "".join(lines), old)


# Copied from hermes-agent v1.0.2 hermes_cli/relay_plugin_cutover.py:9-26; changes: factor prefix.
_POINTER = "HERMES_NEMO_RELAY_PLUGINS_TOML"
_NAMES = tuple(
    "HERMES_NEMO_RELAY_" + name
    for name in (
        "ATOF_ENABLED",
        "ATOF_OUTPUT_DIRECTORY",
        "ATOF_FILENAME",
        "ATOF_MODE",
        "ATIF_ENABLED",
        "ATIF_OUTPUT_DIRECTORY",
        "ATIF_FILENAME_TEMPLATE",
        "ATIF_AGENT_NAME",
        "ATIF_AGENT_VERSION",
        "ATIF_EXPORT_TIMEOUT_S",
        "ATIF_MODEL_NAME",
        "ATIF_SUBAGENT_EXPORT_MODE",
    )
)


# Copied from hermes-agent v1.0.2 hermes_cli/relay_plugin_migrate.py:181-197; changes: take validated image.
def relay(
    target: str, original: bytes, path: str, toml: Image, *, platform: Platform, old: int | None
) -> Image:
    """Pass the target's path spelling and the TOML image serialized for that same platform."""
    lines, _ = _lines(original)
    for i, line in enumerate(lines):
        if any(_defines(target, line, key, platform.fold_env_keys) for key in _NAMES):
            lines[i] = f"# migrated to relay-plugins.toml: {line.rstrip()}\n"
    if not any(_defines(target, line, _POINTER, platform.fold_env_keys) for line in lines):
        lines.append(f"{_POINTER}={_quote(path)}\n")
    return Stream.ENV.image(platform, "".join(lines), old, siblings=(("relay-plugins.toml", toml),))
