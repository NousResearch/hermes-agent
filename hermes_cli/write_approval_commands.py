#!/usr/bin/env python3
"""Shared handlers for the /memory and /skills write-approval subcommands."""

from __future__ import annotations

import contextlib
import json
import logging
import uuid
from typing import Any, List, Optional

from approval import write_approval as wa

logger = logging.getLogger(__name__)


def _fmt_state(subsystem: str) -> str:
    on = wa.write_approval_enabled(subsystem)
    return f"{subsystem}.write_approval = {'on' if on else 'off'}"


def _fmt_pending_list(subsystem: str) -> str:
    records = wa.list_pending(subsystem)
    if not records:
        return f"No pending {subsystem} writes."
    lines = [f"Pending {subsystem} writes ({len(records)}):"]
    for r in records:
        origin = r.get("origin", "foreground")
        tag = " [auto]" if origin == "background_review" else ""
        lines.append(f"  {r['id']}{tag}  {r.get('summary', '')}")
        if subsystem == wa.MEMORY:
            lines.extend(f"      {line}" for line in _matched_entries(r["payload"]))
    lines.append("")
    lines.append(f"Apply: /{subsystem} approve <id>   Reject: /{subsystem} reject <id>")
    if subsystem == wa.SKILLS:
        lines.append("Review full diff: /skills diff <id>")
    return "\n".join(lines)


def handle_pending_subcommand(
    subsystem: str, args: list[str], *, memory_store=None, set_mode_fn=None, memory_manager=None,
    platform: str = "cli") -> Optional[str]:
    """Dispatch a /memory or /skills write-approval subcommand.

    ``memory_store`` applies approved memory writes (CLI passes its live store; gateway a freshly
    loaded one); ``set_mode_fn`` persists the write_approval boolean. ``memory_manager`` is the live
    agent's ``MemoryManager`` (CLI/TUI): an approved memory write is mirrored to its external
    providers once it lands, as an ungated write is at tool-call time. Without one (gateway,
    hermes-write-judge) the profile's configured provider is opened just for the mirror;
    ``platform`` names the surface for that provider's scoping. Returns text for the user, or None
    when the args are not a write-approval subcommand so the caller falls through to its other
    handling (e.g. /skills search).
    """
    if not args:
        return f"{_fmt_state(subsystem)}\n\n" + _fmt_pending_list(subsystem)
    sub, rest = args[0].lower(), args[1:]
    if sub == "pending":
        return _fmt_pending_list(subsystem)
    if sub in {"approve", "apply"}:
        return _approve(subsystem, rest, memory_store, memory_manager, platform)
    if sub in {"reject", "deny", "drop"}:
        return _reject(subsystem, rest)
    if sub == "diff" and subsystem == wa.SKILLS:
        return _diff(rest)
    if sub in {"approval", "mode"}:  # 'mode' kept as a back-compat alias
        return _set_approval(subsystem, rest, set_mode_fn)
    return None  # not ours — caller handles


def _usage(subsystem: str) -> str:
    return f"Usage: /{subsystem} approve|reject <id>  (or 'all')"


def _approve(subsystem: str, rest: list[str], memory_store, memory_manager=None, platform: str = "cli") -> str:
    if not rest:
        return _usage(subsystem)
    target = rest[0]
    records = wa.list_pending(subsystem)
    if not records:
        return f"No pending {subsystem} writes."
    if target.lower() == "all":
        targets = list(records)
    else:
        rec = wa.get_pending(subsystem, target)
        if not rec:
            return f"No pending {subsystem} write with id '{target}'."
        targets = [rec]

    applied, failed, overwritten, patched, removed = 0, [], [], [], []
    mirror = _ProviderMirror(memory_manager, platform) if subsystem == wa.MEMORY else None
    try:
        for rec in targets:
            ok, msg, result = _apply_one(subsystem, rec, memory_store)
            if ok:
                wa.discard_pending(subsystem, rec["id"])
                applied += 1
                if mirror is not None:
                    mirror.notify(rec, result)
                overwritten.extend(f"  {rec['id']}: {text}" for text in _changed_entries(result, "replaced"))
                patched.extend(f"  {rec['id']}: {text}" for text in _changed_entries(result, "patched"))
                removed.extend(f"  {rec['id']}: {text}" for text in _changed_entries(result, "removed"))
            else:
                failed.append(f"{rec['id']}: {msg}")
    finally:
        if mirror is not None:
            mirror.close()

    out = [f"Approved {applied} {subsystem} write(s)."]
    if overwritten:
        # A memory 'replace' overwrites the WHOLE matched entry (#117952); the approver
        # is the last person who can notice a clause went missing, so show what was lost.
        out.append("Overwrote entire entry (re-add anything you still need):")
        out.extend(overwritten)
    if patched:
        # A patch keeps the rest of the entry, so show it as it was, not as lost text.
        out.append("Patched entry (as it was before the edit):")
        out.extend(patched)
    if removed:
        out.append("Removed entry (re-add anything you still need):")
        out.extend(removed)
    if failed:
        out.append("Failed:")
        out.extend(f"  {f}" for f in failed)
    return "\n".join(out)


def _changed_entries(result: dict, kind: str) -> list[str]:
    """Full text of every entry a memory write changed, single-op or batch shape."""
    single = result.get(f"{kind}_entry")
    if kind == "patched" and single is None:
        single = result.get("patched_entry_before")
    batch = result.get(f"{kind}_entries") or {}
    return ([single] if single else []) + [batch[k] for k in sorted(batch, key=int)]


def _matched_entries(payload) -> list[str]:
    """The full entry each staged memory replace/remove is pinned to: the summary shows only
    the old_text search string, and approval applies to this entry, not to that search."""
    from tools.memory_tool import destructive_ops
    return [f"{op['action']}s entry: {op['matched_entry']}" if op.get("matched_entry")
            else f"{op['action']}: unpinned legacy target \u2014 reject and recreate before approving"
            for op in destructive_ops(payload)]


def _apply_one(subsystem: str, rec, memory_store):
    """``(ok, error, result)`` — *result* is the applier's full payload (empty on exceptions)."""
    payload = rec.get("payload", {})
    try:
        if subsystem == wa.MEMORY:
            if memory_store is None:
                return False, "memory store unavailable", {}
            from tools.memory_tool import apply_memory_pending
            result = apply_memory_pending(payload, memory_store)
        else:
            from tools.skill_manager_tool import apply_skill_pending
            result = json.loads(apply_skill_pending(payload, origin=rec.get("origin", "foreground")))
        return bool(result.get("success")), result.get("error", ""), result
    except Exception as e:
        return False, str(e), {}


class _ProviderMirror:
    """Mirrors approved memory writes to external memory providers, as the tool-call bridge
    (``MemoryManager.notify_memory_tool_write``) mirrors an ungated write. A staged write is skipped
    there (it has not landed), so the approve path is the one place it can reach a provider.

    Uses the live agent's manager when the caller has one; otherwise opens the profile's configured
    provider on first use and shuts it down in ``close`` (which drains its queued writes). The
    manager keeps its own gates: profile scope, redaction, and each provider's own settings (e.g.
    Hindsight's ``mirror_builtin_memory``). The write has already landed in MEMORY.md/USER.md, so
    a mirror failure is logged and never reported as a failed approval.
    """

    def __init__(self, manager: Any = None, platform: str = "cli") -> None:
        self._manager = manager
        self._platform = platform or "cli"
        self._owned: Any = None
        self._resolved = manager is not None

    def notify(self, rec: dict, result: dict) -> None:
        try:
            manager = self._resolve()
            if manager is None:
                return
            metadata = {
                "write_origin": "write_approval",
                "execution_context": rec.get("origin") or "foreground",
                "pending_id": rec.get("id") or "",
                "platform": self._platform,
                "tool_name": "memory",
            }
            manager.notify_memory_tool_write(result, rec.get("payload") or {},
                                             build_metadata=lambda: dict(metadata))
        except Exception:
            logger.warning("Approved memory write %s was applied, but mirroring it to the memory provider failed",
                           rec.get("id"), exc_info=True)

    def _resolve(self) -> Any:
        if not self._resolved:
            self._resolved = True
            self._owned = _open_profile_memory_manager(self._platform)
        return self._manager if self._manager is not None else self._owned

    def close(self) -> None:
        owned, self._owned = self._owned, None
        if owned is not None:
            with contextlib.suppress(Exception):
                owned.shutdown_all()


def _open_profile_memory_manager(platform: str) -> Any:
    """A ``MemoryManager`` holding this profile's configured external memory provider, initialized
    for the profile's own home; None when the profile uses built-in memory only or the provider is
    unavailable. The caller shuts it down."""
    from tools.memory_tool import get_builtin_memory_config
    from agent.memory_provider import is_core_memory_provider
    name = str(get_builtin_memory_config().get("provider") or "").strip()
    if is_core_memory_provider(name):
        return None
    from agent import agent_init_memory_provider as provider_init
    from agent.memory_manager import MemoryManager
    from hermes_constants import get_hermes_home
    provider = provider_init.resolve_memory_provider(name)
    if provider is None:
        return None
    manager = MemoryManager()
    manager.add_provider(provider)
    kwargs: dict[str, Any] = {
        "session_id": f"memory-approve-{uuid.uuid4().hex[:12]}",
        "platform": platform or "cli",
        "hermes_home": str(get_hermes_home()),
        "agent_context": "primary",
        "agent_workspace": "hermes",
    }
    with contextlib.suppress(Exception):
        from hermes_cli.profiles import get_active_profile_name
        kwargs["agent_identity"] = get_active_profile_name()
    try:
        if manager.initialize_for_agent(**kwargs):
            return manager
    except Exception:
        logger.warning("Memory provider %r failed to initialize for an approved memory write", name, exc_info=True)
    with contextlib.suppress(Exception):
        manager.shutdown_all()
    return None


def _reject(subsystem: str, rest: list[str]) -> str:
    if not rest:
        return _usage(subsystem)
    target = rest[0]
    if target.lower() == "all":
        n = sum(1 for rec in wa.list_pending(subsystem) if wa.discard_pending(subsystem, rec["id"]))
        return f"Rejected {n} pending {subsystem} write(s)."
    if wa.discard_pending(subsystem, target):
        return f"Rejected pending {subsystem} write '{target}'."
    return f"No pending {subsystem} write with id '{target}'."


def _diff(rest: list[str]) -> str:
    if not rest:
        return "Usage: /skills diff <id>"
    rec = wa.get_pending(wa.SKILLS, rest[0])
    if not rec:
        return f"No pending skill write with id '{rest[0]}'."
    return f"# Pending skill write {rec['id']}: {rec.get('summary', '')}\n\n" + wa.skill_pending_diff(rec)


_APPROVAL_VALUES = {
    **dict.fromkeys(("on", "true", "yes", "1", "enable", "enabled"), True),
    **dict.fromkeys(("off", "false", "no", "0", "disable", "disabled"), False)}


def _set_approval(subsystem: str, rest: list[str], set_mode_fn) -> str:
    """Turn the approval gate on/off for a subsystem."""
    if not rest:
        return (f"{_fmt_state(subsystem)}\n"
                f"Set with: /{subsystem} approval <on|off>")
    arg = rest[0].strip().lower()
    enabled = _APPROVAL_VALUES.get(arg)
    if enabled is None:
        return f"Invalid value '{arg}'. Use: on or off."
    if set_mode_fn is None:
        val = "true" if enabled else "false"
        return (f"To change the {subsystem} approval gate, run:\n"
                f"  hermes config set {subsystem}.write_approval {val}")
    try:
        if set_mode_fn(enabled) is False:  # the setter already said why
            return f"{subsystem}.write_approval was not changed."
    except Exception as e:
        return f"Failed to set {subsystem}.write_approval: {e}"
    return f"{subsystem}.write_approval set to '{'on' if enabled else 'off'}'."
