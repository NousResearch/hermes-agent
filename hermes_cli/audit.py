"""``hermes audit`` — read the per-tool-call audit ledger (``audit_events`` in state.db).

Each row records one tool call together with the initiator of the run that made it
(person / cron / single_query / unattended). ``--unattended`` is the "Nobody watching"
query: everything that ran on the user's authority while nobody was there.
"""

from __future__ import annotations

import json
import time


def _fmt_ts(ts) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(ts)))
    except Exception:
        return str(ts)


def audit_command(args) -> int:
    from persistence_assembly import open_persistence_reader, profile_scope, store_location

    unattended = bool(getattr(args, "unattended", False))
    limit = max(1, min(int(getattr(args, "limit", 50) or 50), 1000))
    as_json = bool(getattr(args, "json", False))

    try:
        _reader = open_persistence_reader(store_location(profile_scope()))
        _handle = _reader.__enter__()
        db = _handle._bound_store().holder()
    except Exception as e:
        print(f"Could not open state.db: {e}")
        return 1
    try:
        rows = db.query_audit_events(
            unattended_only=unattended,
            limit=limit,
            session_id=getattr(args, "session", None) or None,
            tool_name=getattr(args, "tool", None) or None,
            initiator_kind=getattr(args, "initiator", None) or None,
        )
    finally:
        try:
            db.close()
        finally:
            _reader.__exit__(None, None, None)

    if as_json:
        print(json.dumps(rows, ensure_ascii=False, indent=2, default=str))
        return 0
    if not rows:
        label = " unattended (nobody watching)" if unattended else ""
        print(f"No audit events{label}.")
        return 0
    header = f"{'when':<19} {'initiator':<13} {'root':<13} {'tool':<30} {'effect':<10} {'risk':<7} {'err':<3} session"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{_fmt_ts(r['created_at']):<19} "
            f"{(r.get('initiator_kind') or ''):<13} "
            f"{(r.get('root_initiator_kind') or ''):<13} "
            f"{(r.get('tool_name') or '')[:30]:<30} "
            f"{(r.get('effect') or '')[:10]:<10} "
            f"{(r.get('risk') or '')[:7]:<7} "
            f"{'!' if r.get('is_error') else '':<3} "
            f"{str(r.get('session_id') or '')[:40]}"
        )
    if unattended:
        print("\n(nobody watching = runs not started by a person: cron, -q, unattended platforms)")
    return 0
