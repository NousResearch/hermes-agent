#!/usr/bin/env python3
"""Shared handlers for the /memory and /skills write-approval subcommands."""

from __future__ import annotations

import json
from typing import List, Optional

from approval import write_approval as wa


def _fmt_state(subsystem: str) -> str:
    on = wa.write_approval_enabled(subsystem)
    return f"{subsystem}.write_approval = {'on' if on else 'off'}"


def _consolidation_target(record: dict) -> str:
    """Only replayed background deletions forward scheduled job references."""
    payload = record.get("payload")
    if record.get("origin") != "background_review" or not isinstance(payload, dict):
        return ""
    target = payload.get("absorbed_into") if payload.get("action") == "delete" else None
    return target.strip() if isinstance(target, str) else ""


def _fmt_pending_list(subsystem: str) -> str:
    records = wa.list_pending(subsystem)
    if not records:
        return f"No pending {subsystem} writes."
    lines = [f"Pending {subsystem} writes ({len(records)}):"]
    for r in records:
        origin = r.get("origin", "foreground")
        tag = " [auto]" if origin == "background_review" else ""
        summary = r.get("summary", "")
        if subsystem == wa.SKILLS and (target := _consolidation_target(r)):
            summary += f" (consolidation target {target!r})"
        lines.append(f"  {r['id']}{tag}  {summary}")
        if subsystem == wa.MEMORY:
            lines.extend(f"      {line}" for line in _matched_entries(r["payload"]))
    lines.append("")
    lines.append(f"Apply: /{subsystem} approve <id>   Reject: /{subsystem} reject <id>")
    if subsystem == wa.SKILLS:
        lines.append("Review full diff: /skills diff <id>")
    return "\n".join(lines)


def handle_pending_subcommand(
    subsystem: str, args: list[str], *, memory_store=None, set_mode_fn=None) -> Optional[str]:
    """Dispatch a /memory or /skills write-approval subcommand.

    ``memory_store`` applies approved memory writes (CLI passes its live store; gateway a freshly
    loaded one); ``set_mode_fn`` persists the write_approval boolean. Returns text for the user,
    or None when the args are not a write-approval subcommand so the caller falls through to its
    other handling (e.g. /skills search).
    """
    if not args:
        return f"{_fmt_state(subsystem)}\n\n" + _fmt_pending_list(subsystem)
    sub, rest = args[0].lower(), args[1:]
    if sub == "pending":
        return _fmt_pending_list(subsystem)
    if sub in {"approve", "apply"}:
        return _approve(subsystem, rest, memory_store)
    if sub in {"reject", "deny", "drop"}:
        return _reject(subsystem, rest)
    if sub == "diff" and subsystem == wa.SKILLS:
        return _diff(rest)
    if sub in {"approval", "mode"}:  # 'mode' kept as a back-compat alias
        return _set_approval(subsystem, rest, set_mode_fn)
    return None  # not ours — caller handles


def _usage(subsystem: str) -> str:
    return f"Usage: /{subsystem} approve|reject <id>  (or 'all')"


def _approve(subsystem: str, rest: list[str], memory_store) -> str:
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

    sizes = _store_sizes() if memory_store is not None else {}
    applied, failed, overwritten, patched, removed = 0, [], [], [], []
    warnings, touched = [], set()
    for rec in targets:
        rec = wa.get_pending(subsystem, rec["id"]) or rec  # an approval just above may have updated it
        ok, msg, result = _apply_one(subsystem, rec, memory_store)
        if ok:
            wa.discard_pending(subsystem, rec["id"])
            applied += 1
            touched.add(result.get("target"))
            if result.get("cron_warning"):
                warnings.append(f"{rec['id']}: {result['cron_warning']}")
            overwritten.extend(f"  {rec['id']}: {text}" for text in _changed_entries(result, "replaced"))
            patched.extend(f"  {rec['id']}: {text}" for text in _changed_entries(result, "patched"))
            removed.extend(f"  {rec['id']}: {text}" for text in _changed_entries(result, "removed"))
        else:
            failed.append(f"{rec['id']}: {msg}")

    # The summary comes first: Desktop folds a long answer to its first lines.
    out = [f"Approved {applied} {subsystem} write(s)."]
    out.extend(_size_line(store, before, memory_store.size(store))
               for store, before in sizes.items() if store in touched)
    out.append(f"Still waiting for approval: {len(wa.list_pending(subsystem))}")
    out.extend(warnings)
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


_STORE_LABELS = {"memory": "Agent notes", "user": "User profile"}


def _store_sizes() -> dict[str, int]:
    """Characters each memory store holds on disk. Not the live store's count: that is as old as its
    chat, and re-reading the live store here would change what that chat's prompt is built from."""
    from tools.memory_tool import load_on_disk_store
    store = load_on_disk_store()
    return {target: store.size(target)[0] for target in _STORE_LABELS}


def _size_line(target: str, before: int, now: tuple[int, int]) -> str:
    used, limit = now
    return (f"{_STORE_LABELS[target]}: {before:,} \u2192 {used:,} of {limit:,} characters "
            f"({max(limit - used, 0):,} free)")


def _changed_entries(result: dict, kind: str) -> list[str]:
    """Full text of every entry a memory write changed, single-op or batch shape."""
    single = result.get(f"{kind}_entry")
    if kind == "patched" and single is None:
        single = result.get("patched_entry_before")
    batch = result.get(f"{kind}_entries") or {}
    return ([single] if single else []) + [batch[k] for k in sorted(batch, key=int)]


_DESTRUCTIVE_VERBS = {"patch": "patches", "replace": "replaces", "remove": "removes"}


def _matched_entries(payload) -> list[str]:
    """The full entry each staged memory destructive op is pinned to: the summary names only
    the old_text search string, and approval applies to this entry, not to that search."""
    from tools.memory_tool import destructive_ops

    def verb(action: str) -> str:
        return _DESTRUCTIVE_VERBS.get(action, f"{action}s")

    return [f"{verb(op['action'])} entry: {op['matched_entry']}" if op.get("matched_entry")
            else f"{op['action']}: unpinned legacy target \u2014 reject and recreate before approving"
            for op in destructive_ops(payload)]


def _pending_destination_write(destination: str, current_id: str) -> Optional[str]:
    """Check the live queue: earlier approvals may have succeeded or rolled back."""
    from agent.skill_utils import parse_frontmatter
    from tools.skill_manager_tool import _find_skill

    def normalize(name):
        return name.strip().replace("\\", "/").rstrip("/")

    # The replay resolver accepts literal display names, including slashes.
    # Do not rewrite a valid alias into the name of a different skill.
    target = _find_skill(destination)
    if not target:
        destination = normalize(destination)
        target = _find_skill(destination)
    directory_match = False
    if target:
        from tools.skills_tool import _skills_dir
        path = target["path"]
        directory_match = path.name == destination or (
            path.is_relative_to(_skills_dir()) and path.relative_to(_skills_dir()).as_posix() == destination
        )
    for record in wa.list_pending(wa.SKILLS):
        if record["id"] == current_id:
            continue
        payload = record["payload"]
        for op in payload.get("operations") or [payload]:
            name = op.get("name") or payload.get("name")
            if not name:
                continue
            # Resolve display-name aliases and distinguish same-named skills
            # in different categories. A pending create may not resolve yet.
            if op.get("action") == "create":
                if category := op.get("category"):
                    name = f"{category}/{name}"
                if not directory_match:
                    metadata, _ = parse_frontmatter((op.get("content") or "")[:4000])
                    if metadata.get("name") == destination:
                        return record["id"]
            found = _find_skill(name)
            if not found:
                name = normalize(name)
                found = _find_skill(name)
            if name == destination:
                return record["id"]
            if target and found:
                if target["path"].resolve() == found["path"].resolve():
                    return record["id"]
            elif "/" not in name or "/" not in destination:
                if name.rsplit("/", 1)[-1] == destination.rsplit("/", 1)[-1]:
                    return record["id"]
    return None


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
            if payload.get("action") == "delete" and (dest := (payload.get("absorbed_into") or "").strip()):
                if pending := _pending_destination_write(dest, rec["id"]):
                    return False, (f"Kept the source skill. Review pending write {pending} to '{dest}', "
                                   "then verify it covers the source before approving deletion."), {}
            result = json.loads(apply_skill_pending(payload, origin=rec.get("origin", "foreground")))
        return bool(result.get("success")), result.get("error", ""), result
    except Exception as e:
        return False, str(e), {}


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
    preview = wa.skill_pending_diff(rec)
    if target := _consolidation_target(rec):
        preview += (f"\nConsolidation target {target!r}. If applied, Hermes will try to redirect "
                    "scheduled job references that match the old skill name exactly.")
    return f"# Pending skill write {rec['id']}: {rec.get('summary', '')}\n\n" + preview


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
