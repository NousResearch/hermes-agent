#!/usr/bin/env python3
"""Plugin upgrade-preservation verifier (Hermes release-harness hook).

Standalone and stdlib-only. Snapshot/verify are read-only against the home;
the explicit seed command creates controlled fixtures in a disposable home.

  snapshot  walk every plugin tree of a HERMES_HOME (the active home's
            ``plugins/**`` plus each ``profiles/<name>/plugins/**`` tree,
            overridable with --profiles-dir) and record, per entry —
            including EMPTY DIRECTORIES and the tree roots themselves —
            kind (file/dir/symlink/junction), byte size + sha256 for
            regular files, link target, and a recursive fingerprint of a
            symlink's external target (so an externally-owned sidecar
            witness file cannot be tampered with unnoticed) -> JSON file.
  verify    re-walk the same home and diff against a snapshot. FAILS
            (exit 1) on any deleted or modified entry. New entries are
            reported but do not fail: an upgrade may add files; it may
            not take yours away or alter them.

Unreadable paths are a hard error (exit 2), never a silent skip: a
scanner that cannot see a file cannot defend it. The verifier never
creates, deletes or writes anything under the scanned home.

Usage:
  python verify-plugin-preservation.py snapshot --home <HERMES_HOME> --out snap.json
  python verify-plugin-preservation.py verify --home <HERMES_HOME> --snapshot snap.json [--report r.json]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

SCHEMA_VERSION = 2
PROFILES_DIR = "profiles"
PLUGIN_ROOT = "plugins"
CHUNK = 1 << 20
# Upper bound for the recursive fingerprint of a symlink's external target:
# the harness points links at small controlled fixtures, but a stray link at
# a huge tree must not explode the snapshot.
MAX_EXTERNAL_ENTRIES = 10000
MAX_METADATA_BYTES = 4 << 20
INSTALL_METADATA_FILE = ".install-metadata.json"
CATALOG_SIDECAR_FILE = ".hermes-catalog.json"
# Ephemeral staging directories and atomic-write/lock artifacts Hermes creates
# directly under a plugins/ root during install/update; never user plugins.
STAGING_DIR_RE = re.compile(
    r"^(?:\.(?:install|update|repin-preview)-[a-z0-9_]{8}|\.previous-[0-9a-f]{32})$"
)
TRANSIENT_ROOT_FILES = frozenset({".install-metadata.json.lock"})
TRANSIENT_ROOT_FILE_RE = re.compile(
    r"^(?:\.install-metadata\.json\.tmp-[a-z0-9_]{8}\.tmp|\.publish-[a-z0-9_]{8})$"
)
# Per-profile cache markers written while default_plugins / left_core_migration
# installs or retries a catalog plugin in the background.
AUTO_INSTALL_MARKER_PREFIXES = (
    "default-plugins.installing-",
    "default-plugins.placed-",
    "left-core.installing-",
    "left-core.placed-",
)
_CATALOG_SIDECAR_REQUIRED = ("catalog_name", "repo", "sha", "tier", "installed_at")
_LEFT_CORE_ROWS_SOURCE = Path(__file__).resolve().parents[3] / "hermes_cli" / "left_core_migration" / "rows.py"
_LEGACY_KEYS_CACHE: dict[str, set[str]] | None = None
_RECORDED_CONFIG_KEYS = frozenset({"_default_plugins_installed", "_left_core_installed"})
_NULL_SCALARS = frozenset({"", "null", "Null", "NULL", "~"})
_BLOCK_SCALAR_HEADER_RE = re.compile(r"^[|>][+-]?[1-9]?[+-]?$")
_QUOTE_START_PREDECESSORS = frozenset({" ", "\t", ",", "[", "{", ":"})


class ScanError(Exception):
    pass


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _read_file_hash_and_json(path: str) -> tuple[int, str, object]:
    """Read size, sha256, and parsed JSON (when <= MAX_METADATA_BYTES) in one open."""
    h = hashlib.sha256()
    buf = bytearray()
    size = 0
    too_large = False
    with open(path, "rb") as fh:
        while True:
            block = fh.read(CHUNK)
            if not block:
                break
            h.update(block)
            size += len(block)
            if not too_large:
                if len(buf) + len(block) <= MAX_METADATA_BYTES:
                    buf.extend(block)
                else:
                    buf.clear()
                    too_large = True
    parsed = None
    if not too_large:
        try:
            parsed = json.loads(buf.decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError):
            parsed = None
    return size, h.hexdigest(), parsed


def _is_staging_dir_name(name: str) -> bool:
    return bool(STAGING_DIR_RE.fullmatch(name))


def _is_transient_root_file_name(name: str) -> bool:
    return name in TRANSIENT_ROOT_FILES or bool(TRANSIENT_ROOT_FILE_RE.fullmatch(name))


def _is_install_metadata_rel(rel: str, root_rel: str) -> bool:
    return rel == f"{root_rel}/{INSTALL_METADATA_FILE}"


def _is_catalog_sidecar_rel(rel: str, root_rel: str) -> bool:
    prefix = f"{root_rel}/"
    if not rel.startswith(prefix):
        return False
    suffix = rel[len(prefix):]
    return suffix.count("/") == 1 and suffix.endswith(f"/{CATALOG_SIDECAR_FILE}")


def _catalog_sidecar_identity(parsed: object) -> dict | None:
    if not isinstance(parsed, dict):
        return None
    if not all(isinstance(parsed.get(k), str) and parsed.get(k) for k in _CATALOG_SIDECAR_REQUIRED):
        return None
    return {k: v for k, v in parsed.items() if k != "installed_at"}


def _read_json_dict(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _legacy_plugin_keys() -> dict[str, set[str]]:
    global _LEGACY_KEYS_CACHE
    if _LEGACY_KEYS_CACHE is not None:
        return _LEGACY_KEYS_CACHE
    keys: dict[str, set[str]] = {}
    try:
        tree = ast.parse(_LEFT_CORE_ROWS_SOURCE.read_text(encoding="utf-8-sig"))
    except (OSError, SyntaxError, ValueError):
        _LEGACY_KEYS_CACHE = keys
        return keys
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        if fn_name != "LeftCoreFeature":
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        try:
            plugin = ast.literal_eval(kw["plugin"]) if "plugin" in kw else None
        except (ValueError, SyntaxError):
            continue
        if not isinstance(plugin, str) or not plugin:
            continue
        bucket = keys.setdefault(plugin, set())
        for attr in ("plugin_key", "plugin_names"):
            if attr not in kw:
                continue
            try:
                val = ast.literal_eval(kw[attr])
            except (ValueError, SyntaxError):
                continue
            if isinstance(val, str) and val:
                bucket.add(val)
            elif isinstance(val, (tuple, list)):
                bucket.update(x for x in val if isinstance(x, str) and x)
    _LEGACY_KEYS_CACHE = keys
    return keys


def _is_yaml_quote_start(text: str, i: int) -> bool:
    return i == 0 or text[i - 1] in _QUOTE_START_PREDECESSORS


def _yaml_line_indent(raw: str) -> int:
    lead = raw[: len(raw) - len(raw.lstrip(" \t"))]
    if "\t" in lead:
        raise ValueError("tab indentation in YAML")
    return len(lead)


def _advance_yaml_quote(text: str, i: int, quote: str) -> tuple[int, str | None]:
    ch = text[i]
    if quote == "'":
        if ch == "'":
            if i + 1 < len(text) and text[i + 1] == "'":
                return i + 2, "'"
            return i + 1, None
        return i + 1, "'"
    if ch == "\\":
        return i + 2, '"'
    if ch == '"':
        return i + 1, None
    return i + 1, '"'


def _strip_yaml_comment(raw: str) -> str:
    quote: str | None = None
    i = 0
    while i < len(raw):
        if quote is not None:
            i, quote = _advance_yaml_quote(raw, i, quote)
            continue
        ch = raw[i]
        if ch in ("'", '"') and _is_yaml_quote_start(raw, i):
            quote = ch
        elif ch == "#" and (i == 0 or raw[i - 1] in (" ", "\t")):
            return raw[:i].rstrip()
        i += 1
    if quote is not None:
        raise ValueError("unclosed YAML quote")
    return raw.rstrip()


def _parse_yaml_scalar(raw: str) -> str | None:
    text = _strip_yaml_comment(raw).strip()
    if text in _NULL_SCALARS:
        return None
    if text[0] in ("&", "*", "!", "%", "@", "`"):
        raise ValueError(f"unsupported YAML token: {text}")
    if text[0] == '"':
        val = json.loads(text)
        if not isinstance(val, str):
            raise ValueError("expected string")
        return val
    if text[0] == "'":
        if len(text) < 2 or not text.endswith("'"):
            raise ValueError("unclosed single-quoted scalar")
        return text[1:-1].replace("''", "'")
    if text[0] in ("[", "{", "]", "}"):
        raise ValueError(f"unexpected flow delimiter: {text}")
    return text


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    start = 0
    quote: str | None = None
    stack: list[str] = []
    i = 0
    while i < len(text):
        if quote is not None:
            i, quote = _advance_yaml_quote(text, i, quote)
            continue
        ch = text[i]
        if ch in ("'", '"') and _is_yaml_quote_start(text, i):
            quote = ch
        elif ch == "[":
            stack.append("]")
        elif ch == "{":
            stack.append("}")
        elif ch in ("]", "}"):
            if not stack or stack.pop() != ch:
                raise ValueError("unbalanced flow bracket")
        elif ch == sep and not stack:
            parts.append(text[start:i])
            start = i + 1
        i += 1
    if quote is not None or stack:
        raise ValueError("unclosed flow expression")
    parts.append(text[start:])
    return parts


def _scan_flow_brackets(text: str, stack: list[str], *, closed: bool = False) -> bool:
    quote: str | None = None
    i = 0
    while i < len(text):
        if quote is not None:
            i, quote = _advance_yaml_quote(text, i, quote)
            continue
        ch = text[i]
        if closed:
            if ch not in (" ", "\t"):
                raise ValueError("trailing tokens after flow collection")
            i += 1
            continue
        if ch in ("'", '"') and _is_yaml_quote_start(text, i):
            quote = ch
        elif ch == "[":
            stack.append("]")
        elif ch == "{":
            stack.append("}")
        elif ch in ("]", "}"):
            if not stack or stack.pop() != ch:
                raise ValueError("mismatched flow bracket")
            if not stack:
                closed = True
        i += 1
    if quote is not None:
        raise ValueError("unclosed YAML quote")
    return closed


def _collect_flow_value(lines: list[str], start: int, first: str) -> tuple[str, int]:
    chunks = [_strip_yaml_comment(first).strip()]
    stack: list[str] = []
    closed = _scan_flow_brackets(chunks[0], stack)
    idx = start + 1
    while stack and idx < len(lines):
        part = _strip_yaml_comment(lines[idx]).strip()
        if part:
            chunks.append(part)
            closed = _scan_flow_brackets(part, stack, closed=closed)
        idx += 1
    if stack or not closed:
        raise ValueError("unclosed flow collection")
    return " ".join(chunks), idx


def _parse_flow_string_list(text: str) -> set[str]:
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError("malformed flow list")
    inner = text[1:-1].strip()
    if not inner:
        return set()
    out: set[str] = set()
    for raw_item in _split_top_level(inner, ","):
        item = raw_item.strip()
        if not item:
            continue
        val = _parse_yaml_scalar(item)
        if val:
            out.add(val)
    return out


def _split_yaml_kv(line: str, *, flow: bool = False) -> tuple[str, str] | None:
    stripped = _strip_yaml_comment(line)
    quote: str | None = None
    i = 0
    n = len(stripped)
    while i < n:
        if quote is not None:
            i, quote = _advance_yaml_quote(stripped, i, quote)
            continue
        ch = stripped[i]
        if ch in ("'", '"') and _is_yaml_quote_start(stripped, i):
            quote = ch
        elif ch == ":" and (
            i + 1 == n
            or stripped[i + 1] in (" ", "\t")
            or (flow and i > 0 and stripped[i - 1] in ('"', "'"))
        ):
            return stripped[:i].strip(), stripped[i + 1:].strip()
        i += 1
    return None


def _parse_flow_plugins_mapping(text: str) -> tuple[set[str], set[str]]:
    if not (text.startswith("{") and text.endswith("}")):
        raise ValueError("malformed flow mapping")
    enabled: set[str] = set()
    disabled: set[str] = set()
    inner = text[1:-1].strip()
    if not inner:
        return enabled, disabled
    for raw_pair in _split_top_level(inner, ","):
        pair = raw_pair.strip()
        if not pair:
            continue
        kv = _split_yaml_kv(pair, flow=True)
        if kv is None:
            raise ValueError("malformed flow mapping pair")
        key = _parse_yaml_scalar(kv[0])
        if key == "<<":
            raise ValueError("unsupported YAML merge key")
        if key not in ("enabled", "disabled"):
            continue
        val = kv[1].strip()
        if val in _NULL_SCALARS:
            continue
        if val.startswith("["):
            target = enabled if key == "enabled" else disabled
            target.update(_parse_flow_string_list(val))
        elif val[0] in ("&", "*", "!"):
            raise ValueError("unsupported YAML anchor/alias")
    return enabled, disabled


def _skip_block_scalar(lines: list[str], start: int, key_indent: int) -> int:
    idx = start
    while idx < len(lines):
        raw = lines[idx]
        if raw.strip():
            indent = len(raw) - len(raw.lstrip(" "))
            if indent <= key_indent:
                break
        idx += 1
    return idx


def _validate_yaml_inline_value(lines: list[str], idx: int, key_indent: int, rest: str) -> int:
    if not rest:
        return idx + 1
    if rest[0] in ("|", ">"):
        if not _BLOCK_SCALAR_HEADER_RE.fullmatch(rest):
            raise ValueError("malformed YAML block scalar header")
        return _skip_block_scalar(lines, idx + 1, key_indent)
    if rest[0] in ("[", "{"):
        _, nxt = _collect_flow_value(lines, idx, rest)
        return nxt
    if rest[0] in ("]", "}"):
        raise ValueError("unexpected closing flow bracket")
    if rest[0] in ('"', "'"):
        _parse_yaml_scalar(rest)
    return idx + 1


def _skip_yaml_unrelated_value(lines: list[str], idx: int, key_indent: int, rest: str) -> int:
    if rest:
        return _validate_yaml_inline_value(lines, idx, key_indent, rest)
    idx += 1
    while idx < len(lines):
        raw = lines[idx]
        if not raw.strip() or raw.lstrip(" ").startswith("#"):
            idx += 1
            continue
        indent = _yaml_line_indent(raw)
        stripped = raw[indent:]
        if indent < key_indent:
            break
        is_item = stripped == "-" or stripped.startswith("- ")
        if indent == key_indent:
            if not is_item:
                break
            item = _strip_yaml_comment(stripped[1:]).strip()
            idx = _validate_yaml_inline_value(lines, idx, indent, item)
            continue
        if is_item:
            item = _strip_yaml_comment(stripped[1:]).strip()
            idx = _validate_yaml_inline_value(lines, idx, indent, item)
            continue
        kv = _split_yaml_kv(stripped)
        if kv is not None:
            idx = _validate_yaml_inline_value(lines, idx, indent, kv[1])
        else:
            idx = _validate_yaml_inline_value(lines, idx, indent, _strip_yaml_comment(stripped).strip())
    return idx


def _collect_block_string_list(lines: list[str], start: int, key_indent: int) -> tuple[set[str], int]:
    out: set[str] = set()
    idx = start
    list_indent: int | None = None
    while idx < len(lines):
        raw = lines[idx]
        if not raw.strip() or raw.lstrip(" ").startswith("#"):
            idx += 1
            continue
        indent = _yaml_line_indent(raw)
        stripped = raw[indent:]
        if indent < key_indent:
            break
        is_item = stripped == "-" or stripped.startswith("- ")
        if indent == key_indent and not is_item:
            break
        if list_indent is None:
            if not is_item:
                if stripped.startswith("["):
                    flow, nxt = _collect_flow_value(lines, idx, stripped)
                    return _parse_flow_string_list(flow), nxt
                raise ValueError("unsupported block value for string list")
            list_indent = indent
        if indent < list_indent or (indent == list_indent and not is_item):
            break
        if indent == list_indent:
            item_raw = stripped[1:].strip()
            if not item_raw:
                raise ValueError("unsupported multiline sequence item")
            val = _parse_yaml_scalar(item_raw)
            if val:
                out.add(val)
        idx += 1
    return out, idx


def _parse_yaml_list_value(lines: list[str], idx: int, key_indent: int, rest: str) -> tuple[set[str], int]:
    if not rest:
        return _collect_block_string_list(lines, idx + 1, key_indent)
    if rest.startswith("["):
        flow, nxt = _collect_flow_value(lines, idx, rest)
        return _parse_flow_string_list(flow), nxt
    if rest in _NULL_SCALARS:
        return set(), idx + 1
    if rest[0] in ("&", "*", "!"):
        raise ValueError("unsupported YAML anchor/alias")
    return set(), _validate_yaml_inline_value(lines, idx, key_indent, rest)


def _parse_plugins_block(lines: list[str], start: int, parent_indent: int) -> tuple[set[str], set[str], int]:
    enabled: set[str] = set()
    disabled: set[str] = set()
    idx = start
    map_indent: int | None = None
    while idx < len(lines):
        raw = lines[idx]
        if not raw.strip() or raw.lstrip(" ").startswith("#"):
            idx += 1
            continue
        indent = _yaml_line_indent(raw)
        if indent <= parent_indent:
            break
        if map_indent is None:
            if raw[indent:].startswith("{"):
                flow, nxt = _collect_flow_value(lines, idx, raw[indent:])
                en, dis = _parse_flow_plugins_mapping(flow)
                return en, dis, nxt
            map_indent = indent
        if indent < map_indent:
            break
        if indent > map_indent:
            raise ValueError("unexpected indentation in plugins mapping")
        kv = _split_yaml_kv(raw[indent:])
        if kv is None:
            raise ValueError("malformed plugins mapping line")
        key = _parse_yaml_scalar(kv[0])
        if key == "<<":
            raise ValueError("unsupported YAML merge key")
        if key in ("enabled", "disabled"):
            vals, idx = _parse_yaml_list_value(lines, idx, map_indent, kv[1])
            (enabled if key == "enabled" else disabled).update(vals)
            continue
        idx = _skip_yaml_unrelated_value(lines, idx, map_indent, kv[1])
    return enabled, disabled, idx


def _extract_json_config_selections(data: object) -> tuple[set[str], set[str], set[str]] | None:
    if not isinstance(data, dict):
        return None
    plugins = data.get("plugins")
    enabled: set[str] = set()
    disabled: set[str] = set()
    if plugins is not None and not isinstance(plugins, dict):
        return None
    if isinstance(plugins, dict):
        if isinstance(plugins.get("enabled"), list):
            enabled.update(x for x in plugins["enabled"] if isinstance(x, str) and x)
        if isinstance(plugins.get("disabled"), list):
            disabled.update(x for x in plugins["disabled"] if isinstance(x, str) and x)
    recorded: set[str] = set()
    for key in _RECORDED_CONFIG_KEYS:
        vals = data.get(key)
        if isinstance(vals, list):
            recorded.update(str(x) for x in vals if isinstance(x, str) and x)
    return enabled, disabled, recorded


def _parse_plugins_value(
    lines: list[str],
    idx: int,
    parent_indent: int,
    rest: str,
) -> tuple[set[str], set[str], int]:
    if not rest:
        return _parse_plugins_block(lines, idx + 1, parent_indent)
    if rest.startswith("{"):
        flow, nxt = _collect_flow_value(lines, idx, rest)
        en, dis = _parse_flow_plugins_mapping(flow)
        return en, dis, nxt
    if rest in _NULL_SCALARS:
        return set(), set(), idx + 1
    raise ValueError("unsupported plugins config value")


def _parse_yaml_config_selections(text: str) -> tuple[set[str], set[str], set[str]] | None:
    enabled: set[str] = set()
    disabled: set[str] = set()
    recorded: set[str] = set()
    lines = text.splitlines()
    idx = 0
    root_indent: int | None = None
    try:
        while idx < len(lines):
            raw = lines[idx]
            s = raw.strip()
            if not s or s.startswith("#") or s == "...":
                idx += 1
                continue
            if s == "---":
                if root_indent is not None:
                    return None
                idx += 1
                continue
            indent = _yaml_line_indent(raw)
            if root_indent is None:
                root_indent = indent
            if indent != root_indent:
                return None
            kv = _split_yaml_kv(raw[indent:])
            if kv is None:
                return None
            key = _parse_yaml_scalar(kv[0])
            if key == "<<":
                return None
            if key in _RECORDED_CONFIG_KEYS:
                vals, idx = _parse_yaml_list_value(lines, idx, root_indent, kv[1])
                recorded.update(vals)
            elif key == "plugins":
                en, dis, idx = _parse_plugins_value(lines, idx, root_indent, kv[1])
                enabled.update(en)
                disabled.update(dis)
            else:
                idx = _skip_yaml_unrelated_value(lines, idx, root_indent, kv[1])
    except ValueError:
        return None
    return enabled, disabled, recorded


def _read_profile_plugin_selections(profile_home: str) -> tuple[set[str], set[str], set[str]] | None:
    """Return ``(enabled, disabled, recorded)`` from *profile_home*/config.yaml using stdlib only,
    or ``None`` (fail closed: exclude nothing) when config.yaml exists but cannot be parsed safely."""
    cfg_path = os.path.join(profile_home, "config.yaml")
    try:
        with open(cfg_path, "rb") as fh:
            raw_bytes = fh.read(MAX_METADATA_BYTES + 1)
    except FileNotFoundError:
        return set(), set(), set()
    except OSError:
        return None
    if len(raw_bytes) > MAX_METADATA_BYTES:
        return None
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None
    stripped = text.strip()
    if not stripped:
        return set(), set(), set()
    if stripped.startswith("{"):
        try:
            return _extract_json_config_selections(json.loads(stripped))
        except ValueError:
            return None
    return _parse_yaml_config_selections(text)


def _parse_yaml_manifest_name(text: str) -> tuple[str | None, bool]:
    stripped = text.strip()
    if not stripped:
        return None, True
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except ValueError:
            return None, False
        if not isinstance(data, dict):
            return None, False
        name = data.get("name")
        return (name if isinstance(name, str) and name else None), True
    lines = text.splitlines()
    idx = 0
    root_indent: int | None = None
    found_name: str | None = None
    try:
        while idx < len(lines):
            raw = lines[idx]
            s = raw.strip()
            if not s or s.startswith("#") or s == "...":
                idx += 1
                continue
            if s == "---":
                if root_indent is not None:
                    return None, False
                idx += 1
                continue
            indent = _yaml_line_indent(raw)
            if root_indent is None:
                root_indent = indent
            if indent != root_indent:
                return None, False
            kv = _split_yaml_kv(raw[indent:])
            if kv is None:
                return None, False
            key = _parse_yaml_scalar(kv[0])
            if key == "<<":
                return None, False
            if key == "name":
                found_name = _parse_yaml_scalar(kv[1])
                idx += 1
            else:
                idx = _skip_yaml_unrelated_value(lines, idx, root_indent, kv[1])
    except ValueError:
        return None, False
    return found_name, True


def _manifest_name_in_dir(plugin_dir: str) -> tuple[str | None, bool]:
    for filename in ("plugin.yaml", "plugin.yml"):
        path = os.path.join(plugin_dir, filename)
        if not _lstat_exists(path):
            continue
        try:
            with open(path, "rb") as fh:
                raw_bytes = fh.read(MAX_METADATA_BYTES + 1)
            if len(raw_bytes) > MAX_METADATA_BYTES:
                return None, False
            text = raw_bytes.decode("utf-8-sig")
        except (OSError, UnicodeDecodeError):
            return None, False
        return _parse_yaml_manifest_name(text)
    json_path = os.path.join(plugin_dir, "plugin.json")
    if _lstat_exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8-sig") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return None, False
        if not isinstance(data, dict):
            return None, False
        name = data.get("name")
        return (name if isinstance(name, str) and name else None), True
    return None, True


def _plugin_identity_names(root: str, cat_name: str, dir_names: set[str]) -> tuple[set[str], bool]:
    legacy = _legacy_plugin_keys()
    names = {cat_name, *dir_names, *legacy.get(cat_name, ())}
    for dir_name in dir_names:
        dir_path = os.path.join(root, dir_name)
        try:
            if _is_link(dir_path) or not os.path.isdir(dir_path):
                continue
        except OSError:
            continue
        manifest_name, readable = _manifest_name_in_dir(dir_path)
        if not readable:
            return names, False
        if manifest_name:
            names.add(manifest_name)
            names.update(legacy.get(manifest_name, ()))
    return names, True


def _in_flight_auto_plugins(root: str) -> set[str]:
    """Top-level plugin directory names under *root* currently owned by an unfinished
    automatic install (default_plugins or left_core_migration) in that profile."""
    profile_home = os.path.dirname(root)
    cache_dir = os.path.join(profile_home, "cache")
    try:
        cache_names = os.listdir(cache_dir)
    except OSError:
        return set()
    markers = {
        name[len(prefix):]
        for name in cache_names
        for prefix in AUTO_INSTALL_MARKER_PREFIXES
        if name.startswith(prefix) and len(name) > len(prefix)
    }
    if not markers:
        return set()
    selections = _read_profile_plugin_selections(profile_home)
    if selections is None:
        return set()
    enabled, disabled, recorded = selections
    chosen = enabled | disabled
    cat_to_dirs: dict[str, set[str]] = {m: {m} for m in markers}
    meta = _read_json_dict(os.path.join(root, INSTALL_METADATA_FILE))
    if meta:
        for dir_name, row in meta.items():
            if not isinstance(row, dict):
                continue
            block = row.get("catalog")
            cat_name = block.get("name") if isinstance(block, dict) else row.get("catalog_name")
            if isinstance(cat_name, str) and cat_name in cat_to_dirs:
                cat_to_dirs[cat_name].add(dir_name)
    in_flight: set[str] = set()
    for cat_name, dir_names in cat_to_dirs.items():
        if cat_name in recorded:
            continue
        identity, readable = _plugin_identity_names(root, cat_name, dir_names)
        if not readable or (identity & chosen):
            continue
        in_flight.update(dir_names)
    return in_flight


def _is_link(path: str) -> bool:
    """True for symlinks everywhere, and for NTFS junctions on Windows
    (st.islink() is False for junctions, but readlink() works). POSIX
    behavior is untouched: FILE_ATTRIBUTE_REPARSE_POINT only exists on NT."""
    if os.path.islink(path):
        return True
    st = os.lstat(path)
    reparse = getattr(st, "st_file_attributes", 0)
    return bool(reparse & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _lstat_exists(path: str) -> bool:
    """Exists including dangling symlinks/junctions (os.path.exists hides
    those by resolving)."""
    try:
        os.lstat(path)
        return True
    except FileNotFoundError:
        return False


def plugin_roots(home: str, profiles_dir: str | None = None) -> list[str]:
    """Every plugin tree that must survive an upgrade: the active home's
    plugins/ root plus each profile's plugins/ root (found under
    profiles_dir, default <home>/profiles). Roots are detected with lstat so
    a root that is itself a (possibly dangling) symlink is still scanned and
    fingerprinted. Returns stable "<home>/..." labels for existing roots."""
    roots: list[str] = []
    if _lstat_exists(os.path.join(home, PLUGIN_ROOT)):
        roots.append("<home>/" + PLUGIN_ROOT)
    profiles = profiles_dir or os.path.join(home, PROFILES_DIR)
    if os.path.isdir(profiles):
        for name in sorted(os.listdir(profiles)):
            p_root = os.path.join(profiles, name, PLUGIN_ROOT)
            if _lstat_exists(p_root):
                label = os.path.relpath(p_root, home).replace(os.sep, "/")
                roots.append("<home>/" + label)
    return roots


def _fingerprint_tree(root: str, budget: list[int]) -> dict:
    """Recursive content fingerprint of a directory (used for the EXTERNAL
    target of a plugin-runtime symlink: the sidecar witness is owned outside
    the home, so its content must be hashed here, not just listed)."""
    out: dict[str, dict] = {}
    def _on_walk_error(exc: OSError) -> None:
        raise ScanError(f"unreadable under {root}: {exc}") from exc
    for dirpath, dirnames, filenames in os.walk(root, onerror=_on_walk_error):
        dirnames.sort()
        for name in sorted(dirnames) + sorted(filenames):
            if budget[0] <= 0:
                raise ScanError(f"external target too large to fingerprint: {root}")
            budget[0] -= 1
            abs_path = os.path.join(dirpath, name)
            rel = os.path.relpath(abs_path, root).replace(os.sep, "/")
            if _is_link(abs_path):
                out[rel] = {"kind": "symlink", "target": os.readlink(abs_path)}
            elif os.path.isdir(abs_path):
                out[rel] = {"kind": "dir"}
            elif os.path.isfile(abs_path):
                st = os.lstat(abs_path)
                out[rel] = {"kind": "file", "size": st.st_size,
                            "sha256": _sha256_file(abs_path)}
            else:
                out[rel] = {"kind": "other"}
    return out


def _file_record(abs_path: str, rel: str, root_rel: str, in_flight: set[str]) -> dict:
    if _is_install_metadata_rel(rel, root_rel):
        size, sha256, parsed = _read_file_hash_and_json(abs_path)
        rec: dict = {"kind": "file", "size": size, "sha256": sha256}
        if isinstance(parsed, dict):
            rec["install_metadata"] = {k: v for k, v in parsed.items() if k not in in_flight}
        return rec
    if _is_catalog_sidecar_rel(rel, root_rel):
        size, sha256, parsed = _read_file_hash_and_json(abs_path)
        rec = {"kind": "file", "size": size, "sha256": sha256}
        identity = _catalog_sidecar_identity(parsed)
        if identity is not None:
            rec["catalog_sidecar"] = identity
        return rec
    st = os.lstat(abs_path)
    return {"kind": "file", "size": st.st_size, "sha256": _sha256_file(abs_path)}


def _entry_record(
    abs_path: str,
    rel: str = "",
    root_rel: str = "",
    in_flight: set[str] | None = None,
) -> dict:
    if _is_link(abs_path):
        rec: dict = {"kind": "symlink", "target": os.readlink(abs_path)}
        resolved = os.path.realpath(abs_path)
        rec["target_resolves"] = os.path.exists(resolved)
        if rec["target_resolves"]:
            if os.path.isfile(resolved):
                rec["target_kind"] = "file"
                rec["target_sha256"] = _sha256_file(resolved)
            elif os.path.isdir(resolved):
                rec["target_kind"] = "dir"
                rec["target_tree"] = _fingerprint_tree(resolved, [MAX_EXTERNAL_ENTRIES])
        return rec
    if os.path.isdir(abs_path):
        return {"kind": "dir"}
    if os.path.isfile(abs_path):
        return _file_record(abs_path, rel, root_rel, in_flight or set())
    return {"kind": "other"}


def _is_skipped_root_dir(abs_path: str, name: str, in_flight: set[str]) -> bool:
    if not (_is_staging_dir_name(name) or name in in_flight):
        return False
    try:
        return not _is_link(abs_path)
    except FileNotFoundError:
        return True


def _is_skipped_root_file(abs_path: str, name: str) -> bool:
    if not _is_transient_root_file_name(name):
        return False
    try:
        return not _is_link(abs_path)
    except FileNotFoundError:
        return True


def _walk_plugin_root(
    home: str,
    root_rel: str,
    entries: dict[str, dict],
    *,
    baseline_entries: set[str] | None = None,
) -> None:
    root = os.path.normpath(os.path.join(home, root_rel.replace("/", os.sep)))
    # The root itself is an entry: if it is a symlink its identity and
    # target are recorded; if a plain dir it anchors empty-dir coverage.
    entries[root_rel] = _entry_record(root)
    if _is_link(root):
        return  # walking through it would double-record its target
    in_flight = _in_flight_auto_plugins(root)
    if baseline_entries is not None:
        prefix = f"{root_rel}/"
        baseline_dirs = {
            key[len(prefix):].split("/", 1)[0]
            for key in baseline_entries
            if key.startswith(prefix)
        }
        skip_dirs = in_flight - baseline_dirs
        metadata_in_flight: set[str] = set()
    else:
        skip_dirs = in_flight
        metadata_in_flight = in_flight

    def _on_walk_error(exc: OSError) -> None:
        raise ScanError(f"unreadable under {root}: {exc}") from exc

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False,
                                                onerror=_on_walk_error):
        at_root = dirpath == root
        kept_dirs: list[str] = []
        for name in sorted(dirnames):
            abs_path = os.path.join(dirpath, name)
            if at_root and _is_skipped_root_dir(abs_path, name, skip_dirs):
                continue
            rel = os.path.relpath(abs_path, home).replace(os.sep, "/")
            entries[rel] = _entry_record(abs_path, rel, root_rel, metadata_in_flight)
            if not _is_link(abs_path):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            abs_path = os.path.join(dirpath, name)
            if at_root and _is_skipped_root_file(abs_path, name):
                continue
            rel = os.path.relpath(abs_path, home).replace(os.sep, "/")
            entries[rel] = _entry_record(abs_path, rel, root_rel, metadata_in_flight)


def snapshot_home(
    home: str,
    profiles_dir: str | None = None,
    *,
    baseline_entries: set[str] | None = None,
) -> dict:
    home = os.path.abspath(home)
    roots = plugin_roots(home, profiles_dir)
    entries: dict[str, dict] = {}
    for root_label in roots:
        _walk_plugin_root(
            home,
            root_label[len("<home>/"):],
            entries,
            baseline_entries=baseline_entries,
        )
    return {
        "schema": SCHEMA_VERSION,
        "home": home,
        "roots": roots,
        "entries": entries,
    }


def _entries_equal(before_rec: dict, after_rec: dict) -> bool:
    if before_rec == after_rec:
        return True
    return (
        before_rec.get("kind") == "file"
        and after_rec.get("kind") == "file"
        and before_rec.get("size") == after_rec.get("size")
        and before_rec.get("sha256") == after_rec.get("sha256")
    )


def _json_equal(a: object, b: object) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return len(a) == len(b) and all(k in b and _json_equal(v, b[k]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _modification_tolerated(before_rec: dict, after_rec: dict) -> bool:
    if before_rec.get("kind") != "file" or after_rec.get("kind") != "file":
        return False
    old_sidecar = before_rec.get("catalog_sidecar")
    new_sidecar = after_rec.get("catalog_sidecar")
    if isinstance(old_sidecar, dict) and isinstance(new_sidecar, dict) and _json_equal(old_sidecar, new_sidecar):
        return True
    old_meta = before_rec.get("install_metadata")
    new_meta = after_rec.get("install_metadata")
    if isinstance(old_meta, dict) and isinstance(new_meta, dict):
        return all(k in new_meta and _json_equal(v, new_meta[k]) for k, v in old_meta.items())
    return False


def verify_home(home: str, snap: dict) -> dict:
    home = os.path.abspath(home)
    before = snap["entries"]
    now = snapshot_home(home, snap.get("_profiles_dir"), baseline_entries=set(before))["entries"]
    deleted = sorted(set(before) - set(now))
    added = sorted(set(now) - set(before))
    modified = {}
    tolerated_modified: list[str] = []
    for key in sorted(set(before) & set(now)):
        if _entries_equal(before[key], now[key]):
            continue
        if _modification_tolerated(before[key], now[key]):
            tolerated_modified.append(key)
        else:
            modified[key] = {"before": before[key], "after": now[key]}
    return {
        "schema": SCHEMA_VERSION,
        "home": home,
        "snapshot_roots": snap["roots"],
        "counts": {
            "before": len(before),
            "after": len(now),
            "deleted": len(deleted),
            "modified": len(modified),
            "added": len(added),
            "tolerated_modified": len(tolerated_modified),
        },
        "deleted": deleted,
        "modified": modified,
        "tolerated_modified": tolerated_modified,
        "added": added,
        "ok": not deleted and not modified,
    }


def seed_fixtures(home: Path, external: Path) -> None:
    """Only create fresh fixtures; retries must not repair damaged witnesses."""
    wrapper = home / "plugins/mnemosyne-wrapper"
    profile = home / "profiles/e2e-preserve/plugins/second-plugin"
    for path in (wrapper, profile, external):
        if os.path.lexists(path):
            raise FileExistsError(f"refusing to replace preservation fixture: {path}")
    for path in (wrapper, profile, external):
        path.mkdir(parents=True)
    (wrapper / "mnemosyne-wrapper.json").write_text(
        '{"wrapper":true,"marker":"mnemosyne-wrapper","owner":"e2e-preservation"}\n', encoding="utf-8")
    (wrapper / "plugin.py").write_text('# directory wrapper fixture: no dependencies\n', encoding="utf-8")
    (profile / "marker.json").write_text('{"plugin":"second-plugin"}\n', encoding="utf-8")
    (profile / "data.bin").write_bytes(b"profile-plugin-bytes\n")
    (external / "sidecar-witness.txt").write_text("external-sidecar-witness-v1\n", encoding="utf-8")
    (external / "engine.bin").write_bytes(b"\x00\x01\x02external-engine\n")
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(external.resolve()), str(wrapper / "runtime"))
    else:
        (wrapper / "runtime").symlink_to(external.resolve(), target_is_directory=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    p_seed = sub.add_parser("seed", help="create fresh controlled fixtures in a disposable home")
    p_seed.add_argument("--home", required=True)
    p_seed.add_argument("--external", required=True)

    p_snap = sub.add_parser("snapshot", help="record plugin-tree state to JSON")
    p_snap.add_argument("--home", required=True)
    p_snap.add_argument("--out", required=True)
    p_snap.add_argument("--profiles-dir",
                        help="override the profiles root (default <home>/profiles)")

    p_ver = sub.add_parser("verify", help="compare current state to a snapshot")
    p_ver.add_argument("--home", required=True)
    p_ver.add_argument("--snapshot", required=True)
    p_ver.add_argument("--profiles-dir")
    p_ver.add_argument("--report")

    args = ap.parse_args(argv)

    if args.mode == "seed":
        seed_fixtures(Path(args.home), Path(args.external))
        return 0

    if not os.path.isdir(os.path.abspath(args.home)):
        print(f"error: --home is not a directory: {args.home}", file=sys.stderr)
        return 2

    if args.mode == "snapshot":
        try:
            snap = snapshot_home(args.home, args.profiles_dir)
        except (OSError, ScanError) as exc:
            print(f"snapshot failed: {exc}", file=sys.stderr)
            return 2
        if not snap["entries"]:
            print("snapshot INCONCLUSIVE: ZERO entries", file=sys.stderr)
            return 3
        if args.profiles_dir:
            snap["_profiles_dir"] = args.profiles_dir
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(snap, fh, indent=2, sort_keys=True)
        print(
            f"snapshot: {len(snap['entries'])} entries across "
            f"{len(snap['roots'])} plugin root(s) -> {args.out}"
        )
        return 0

    with open(args.snapshot, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    if args.profiles_dir:
        snap["_profiles_dir"] = args.profiles_dir
    try:
        report = verify_home(args.home, snap)
    except (OSError, ScanError) as exc:
        print(f"verify failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            fh.write(rendered)
    if not snap["entries"]:
        print(
            "PLUGIN PRESERVATION INCONCLUSIVE: the snapshot is empty; "
            "refusing to claim preservation over zero recorded entries.",
            file=sys.stderr,
        )
        return 3
    if report["ok"]:
        c = report["counts"]
        tolerated = c.get("tolerated_modified", 0)
        extra = f", {tolerated} tolerated" if tolerated else ""
        print(
            f"plugin preservation OK: {c['before']} entries intact "
            f"({c['added']} added, 0 deleted, 0 modified{extra})"
        )
        return 0
    print(rendered, file=sys.stderr)
    print(
        "PLUGIN PRESERVATION FAILED: "
        f"{report['counts']['deleted']} deleted, "
        f"{report['counts']['modified']} modified",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
