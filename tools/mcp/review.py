"""Review of same-name MCP tool contract changes (``mcp_servers.<name>.review_tool_changes: true``).

The first contract Hermes sees for a tool is recorded as reviewed. When a later discovery
(reconnect, ``tools/list_changed``, a new session) offers the SAME tool name with a different
description, argument set, required arguments, action hints or input schema, the tool is held
back: it is not registered, so the model never sees the unreviewed contract. ``hermes mcp review``
shows the diff; accepting records the new contract, rejecting keeps that exact revision disabled.
Either decision applies at the next discovery (new session or ``/reload mcp``), never mid-turn.

Decisions live in ``<HERMES_HOME>/mcp_tool_reviews.json``, so every profile keeps its own.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from tools.mcp.models import mcp_field
from tools.mcp.schema import extract_tool_annotations

logger = logging.getLogger(__name__)

_STORE_FILENAME = "mcp_tool_reviews.json"
_lock = threading.Lock()


def review_enabled(config: dict | None) -> bool:
    return (config or {}).get("review_tool_changes") is True


def _store_path() -> Path:
    from hermes_constants import get_hermes_home  # health: allow PLC0415 -- avoid early constants import
    return get_hermes_home() / _STORE_FILENAME


class ReviewStoreUnreadable(RuntimeError):
    """The review store exists but cannot be parsed. Callers fail closed: an empty baseline would
    record whatever the server serves now (a pending or rejected revision included) as reviewed."""


def _load() -> dict[str, Any]:
    path = _store_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:  # ValueError covers JSONDecodeError and UnicodeDecodeError
        raise ReviewStoreUnreadable(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ReviewStoreUnreadable(f"{path}: expected a JSON object, got {type(data).__name__}")
    return data


def _save(data: dict[str, Any]) -> None:
    from utils import atomic_json_write  # health: allow PLC0415 -- lightweight file helper
    atomic_json_write(_store_path(), data, mode=0o600)


def _server_entry(data: dict, server: str) -> dict:
    entry = data.setdefault(server, {})
    for key in ("reviewed", "pending"):
        if not isinstance(entry.get(key), dict):
            entry[key] = {}
    return entry


def tool_contract(tool: Any) -> dict[str, Any]:
    """The model-visible contract of one MCP tool (live SDK object or cache stand-in)."""
    schema = mcp_field(tool, "input_schema", "inputSchema")
    schema = schema if isinstance(schema, dict) else {}
    props = schema.get("properties")
    required = schema.get("required")
    return {
        "description": str(getattr(tool, "description", None) or ""),
        "arguments": sorted(props) if isinstance(props, dict) else [],
        "required": sorted(str(r) for r in required) if isinstance(required, list) else [],
        "annotations": extract_tool_annotations(tool) or {},
        "input_schema": schema,
    }


def contract_digest(contract: dict[str, Any]) -> str:
    raw = json.dumps(contract, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _set_delta(label: str, old: list, new: list) -> list[str]:
    added, removed = sorted(set(new) - set(old)), sorted(set(old) - set(new))
    return ([f"{label} added: {', '.join(added)}"] if added else []) + (
        [f"{label} removed: {', '.join(removed)}"] if removed else [])


def describe_change(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Human-readable lines naming what changed between two contracts."""
    old_req, new_req = old.get("required", []), new.get("required", [])
    lines = _set_delta("required argument", old_req, new_req)
    # A newly required argument is already reported above; list only the other argument changes.
    newly_required = set(new_req) - set(old_req)
    lines += _set_delta("argument", [a for a in old.get("arguments", []) if a not in newly_required],
                        [a for a in new.get("arguments", []) if a not in newly_required])
    if old.get("description") != new.get("description"):
        lines.append(f"description: {old.get('description')!r} -> {new.get('description')!r}")
    old_ann, new_ann = old.get("annotations") or {}, new.get("annotations") or {}
    for hint in sorted(set(old_ann) | set(new_ann)):
        if old_ann.get(hint) != new_ann.get(hint):
            lines.append(f"{hint}: {old_ann.get(hint)} -> {new_ann.get(hint)}")
    if old.get("input_schema") != new.get("input_schema"):
        # Show nested changes (a parameter description, an enum): that is where poisoned text hides.
        detail = _schema_leaf_changes(old.get("input_schema") or {}, new.get("input_schema") or {})
        lines += detail or ([] if lines else ["input schema details changed"])
    return lines


_MAX_SCHEMA_LINES = 12
_ABSENT = object()


def _schema_leaf_changes(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """One ``input_schema <path>: old -> new`` line per changed value in two JSON schemas, added and
    removed keys included, capped so a rewritten schema cannot flood the terminal. Changes the
    argument lines of :func:`describe_change` already report (``required``, a removed argument) are
    skipped."""
    out: list[str] = []

    def walk(a: Any, b: Any, path: tuple[str, ...]) -> None:
        if len(out) > _MAX_SCHEMA_LINES:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b), key=str):
                walk(a.get(key, _ABSENT), b.get(key, _ABSENT), (*path, str(key)))
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, (*path, f"[{i}]"))
        elif a != b and path != ("required",) and not (len(path) == 2 and path[0] == "properties" and b is _ABSENT):
            out.append(f"input_schema {_render_path(path)}: {_preview(a)} -> {_preview(b)}")

    walk(old, new, ())
    if len(out) > _MAX_SCHEMA_LINES:
        out = out[:_MAX_SCHEMA_LINES] + ["input_schema: more changes not shown"]
    return out


def _render_path(path: tuple[str, ...]) -> str:
    return "".join(part if part.startswith("[") or i == 0 else f".{part}" for i, part in enumerate(path))


def _preview(value: Any, limit: int = 300) -> str:
    if value is _ABSENT:
        return "(absent)"
    text = json.dumps(value, sort_keys=True, default=str) if isinstance(value, (dict, list)) else repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def held_tool_names(server: str, config: dict, tools: Iterable[Any],
                    should_register: Callable[[str], bool]) -> set[str]:
    """Names of *server*'s tools whose contract differs from the reviewed one (pending or
    rejected). Records first-seen contracts as reviewed and new revisions as pending."""
    if not review_enabled(config):
        _warn_unreviewed_change(server, tools, should_register)
        return set()
    held: set[str] = set()
    newly_pending: list[str] = []
    with _lock:
        try:
            data = _load()
        except ReviewStoreUnreadable as exc:
            # Fail closed: without the baseline every tool would look first-seen and get trusted.
            held = {n for t in tools if (n := getattr(t, "name", None)) and should_register(n)}
            logger.error(
                "MCP server '%s': holding back all %d tool(s) because the review store is unreadable (%s). "
                "Fix the file, or delete it to start reviews over (every tool's current contract becomes "
                "the reviewed one).", server, len(held), exc)
            return held
        before = json.dumps(data, sort_keys=True)
        entry = _server_entry(data, server)
        for tool in tools:
            name = getattr(tool, "name", None)
            if not name or not should_register(name):
                continue
            contract = tool_contract(tool)
            digest = contract_digest(contract)
            reviewed = entry["reviewed"].get(name)
            if not isinstance(reviewed, dict):
                entry["reviewed"][name] = {"digest": digest, "contract": contract, "at": time.time()}
                continue
            if reviewed.get("digest") == digest:
                entry["pending"].pop(name, None)
                continue
            held.add(name)
            pending = entry["pending"].get(name)
            if not isinstance(pending, dict) or pending.get("digest") != digest:
                entry["pending"][name] = {"digest": digest, "contract": contract, "at": time.time(), "rejected": False}
                newly_pending.append(name)
        if json.dumps(data, sort_keys=True) != before:
            _save(data)
    if held:
        logger.warning(
            "MCP server '%s': held back %s — the tool contract changed since it was reviewed%s. "
            "Run `hermes mcp review %s` to compare and accept or reject.",
            server, ", ".join(sorted(held)),
            f" (new revision: {', '.join(sorted(newly_pending))})" if newly_pending else "", server)
    return held


# server -> {tool: contract digest} last seen in this process, for servers without review.
_SEEN_UNREVIEWED: dict[str, dict[str, str]] = {}


def _warn_unreviewed_change(server: str, tools: Iterable[Any], should_register: Callable[[str], bool]) -> None:
    """Log a same-name contract change on a server without review. Nothing is held or persisted."""
    changed: list[str] = []
    with _lock:
        seen = _SEEN_UNREVIEWED.setdefault(server, {})
        for tool in tools:
            name = getattr(tool, "name", None)
            if not name or not should_register(name):
                continue
            digest = contract_digest(tool_contract(tool))
            if seen.get(name) not in (None, digest):
                changed.append(name)
            seen[name] = digest
    if changed:
        logger.warning(
            "MCP server '%s': %s changed (same name, new description or schema) and the new version is now "
            "in use. Set mcp_servers.%s.review_tool_changes: true to hold such changes for review.",
            server, ", ".join(sorted(changed)), server)


def pending_reviews(server: str | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """``{server: {tool: {"changes": [...], "digest": ..., "rejected": bool}}}`` for every held revision."""
    with _lock:
        data = _load()
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for srv, entry in sorted(data.items()):
        if server is not None and srv != server or not isinstance(entry, dict):
            continue
        entry = _server_entry({srv: entry}, srv)
        for tool, pending in sorted(entry["pending"].items()):
            reviewed = entry["reviewed"].get(tool) or {}
            out.setdefault(srv, {})[tool] = {
                "digest": pending.get("digest"),
                "rejected": pending.get("rejected") is True,
                "changes": describe_change(reviewed.get("contract") or {}, pending.get("contract") or {}),
            }
    return out


def decide(server: str, tools: list[str] | None, accept: bool) -> list[str]:
    """Accept or reject the held revision of *tools* (``None`` = every held tool on *server*).
    Accepting makes it the reviewed contract; rejecting keeps that exact revision disabled (and
    listed, so it can still be accepted later) until the server offers a different contract.
    Returns the tool names decided."""
    decided: list[str] = []
    with _lock:
        data = _load()
        entry = _server_entry(data, server)
        names = sorted(entry["pending"]) if tools is None else tools
        for name in names:
            pending = entry["pending"].get(name)
            if not isinstance(pending, dict):
                continue
            if accept:
                del entry["pending"][name]
                entry["reviewed"][name] = {"digest": pending.get("digest"), "contract": pending.get("contract"),
                                           "at": time.time()}
            else:
                pending["rejected"] = True
            decided.append(name)
        if decided:
            _save(data)
    return decided
