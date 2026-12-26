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


def _load() -> dict[str, Any]:
    path = _store_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    except Exception:
        logger.warning("Could not read MCP tool review store %s; treating it as empty", path, exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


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
    if not lines and old.get("input_schema") != new.get("input_schema"):
        lines.append("input schema details changed (types, enums or nested fields)")
    return lines


def held_tool_names(server: str, config: dict, tools: Iterable[Any],
                    should_register: Callable[[str], bool]) -> set[str]:
    """Names of *server*'s tools whose contract differs from the reviewed one (pending or
    rejected). Records first-seen contracts as reviewed and new revisions as pending."""
    if not review_enabled(config):
        return set()
    held: set[str] = set()
    newly_pending: list[str] = []
    with _lock:
        data = _load()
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
