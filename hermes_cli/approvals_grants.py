"""``hermes approvals grant`` / ``hermes approvals grants`` — scoped, expiring
approvals (port of goose's ``ToolPermissionStore``).

A grant covers ONE exact command (context hash of the real arguments), optionally
with a TTL, and is listed/revoked via ``hermes approvals grants``. It never widens
to a command pattern and never outranks the hard floors (hardline, user deny rules,
semantic floors) — see tools/approval.py ``_command_matches_scoped_grant``.
"""
from __future__ import annotations

import json
import time

from tools.approval_grants import (
    grant as store_grant,
    list_grants,
    revoke,
    revoke_all,
)


def _command_from(args) -> str:
    words = list(getattr(args, "command_words", []) or [])
    if words and words[0] == "--":
        words = words[1:]
    return " ".join(words).strip()


def grant_command(args) -> int:
    command = _command_from(args)
    if not command:
        print("usage: hermes approvals grant -- <command> [--minutes N] [--label TEXT] [--json]")
        return 1
    minutes = getattr(args, "minutes", None)
    ttl = None
    if minutes is not None:
        minutes = float(minutes)
        ttl = minutes * 60 if minutes > 0 else None  # 0 or negative = no expiry
    label = getattr(args, "label", "") or command
    entry = store_grant("terminal", {"command": command}, ttl_seconds=ttl, label=label)
    if getattr(args, "json", False):
        print(json.dumps(entry, indent=2))
        return 0
    exp = entry["expires_at"]
    exp_text = "no expiry" if exp is None else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(exp))
    print(f"Granted scoped approval for: {command!r}")
    print(f"  context key : {entry['context_key']}")
    print(f"  expires     : {exp_text}")
    print("Covers ONLY this exact command (args-hashed). List/revoke: hermes approvals grants")
    return 0


def _resolve_key(key: str) -> str | None:
    live = list_grants()
    if any(g["context_key"] == key for g in live):
        return key
    pref = [g for g in live if g["context_key"].startswith(key)]
    if len(pref) == 1:
        return pref[0]["context_key"]
    return None


def grants_command(args) -> int:
    if getattr(args, "clear", False):
        n = revoke_all()
        print(f"Revoked {n} scoped grant(s).")
        return 0
    revoke_key = getattr(args, "revoke", None)
    if revoke_key:
        full = _resolve_key(revoke_key)
        if full is None:
            print(f"No scoped grant matches key {revoke_key!r}.")
            return 1
        revoke(full)
        print(f"Revoked scoped grant {full[:16]}…")
        return 0
    rows = list_grants()
    if getattr(args, "json", False):
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print("No live scoped grants. Create one: hermes approvals grant -- <command> --minutes 60")
        return 0
    now = time.time()
    print(f"{'expires':<20} {'tool':<10} key              label")
    print("-" * 78)
    for g in sorted(rows, key=lambda g: g.get("expires_at") or float("inf")):
        exp = g.get("expires_at")
        exp_text = "never" if exp is None else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(exp))
        if exp is not None and exp <= now:
            exp_text += " (expired)"
        print(f"{exp_text:<20} {g.get('tool', ''):<10} {g['context_key'][:16]:<16} {g.get('label', '')[:40]}")
    print("\nRevoke: hermes approvals grants --revoke <key|prefix>   |   --clear for all")
    return 0
