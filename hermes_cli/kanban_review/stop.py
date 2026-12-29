"""Review lineage and the three-verdict stop. Writers run inside the caller's transaction."""

from __future__ import annotations

import re
import sqlite3

from hermes_cli import kanban_db as kb

LIMIT = 3
HELD = "Review stopped; owner must unblock the stopped card with --clean-replacement DISPOSITION"


def root(conn: sqlite3.Connection, tid: str) -> str:
    event = kb._latest_event(conn, tid, "review_for")
    return kb._json_dict(event["payload"])["root"] if event else tid


def handoff_root(conn, tid, metadata):
    """Only explicit review edges count. Never pool unrelated dependencies or match prose."""
    current = root(conn, tid)
    if not isinstance(metadata, dict) or "review_for" not in metadata:
        return current
    parent = kb._nonblank_str(metadata["review_for"])
    if not parent or not conn.execute(
        "SELECT 1 FROM task_links WHERE child_id = ? AND parent_id = ?", (tid, parent),
    ).fetchone():
        return None
    target = root(conn, parent)
    if target == current:
        return current
    if current != tid or kb._latest_event(conn, tid, "review_requested") or kb._latest_event(conn, tid, "review_member"):
        return None
    return target


def phase(conn, lineage):
    row = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? AND kind IN "
        "('review_stopped', 'review_replacement', 'replacement_submitted', 'review_approved') "
        "ORDER BY id DESC LIMIT 1", (lineage,),
    ).fetchone()
    if not row or row["kind"] == "review_approved":
        return None, None
    return row["kind"], kb._json_dict(row["payload"]).get("card")


def held(conn, tid, *, review=False):
    state, card = phase(conn, root(conn, tid))
    allowed = "replacement_submitted" if review else "review_replacement"
    return state is not None and (state != allowed or card != tid)


def candidate(metadata):
    if not isinstance(metadata, dict):
        return "unverified"
    for field in ("candidate_sha256", "candidate_zip_sha256", "commit"):
        value = metadata.get(field)
        pattern = r"[0-9a-fA-F]{7,64}" if field == "commit" else r"[0-9a-fA-F]{64}"
        if isinstance(value, str) and re.fullmatch(pattern, value):
            return value.lower()
    return "unverified"


def rejected(conn, lineage):
    """Read the actual verdict stream, including existing boards. Events, not run outcomes,
    count; recover a legacy digest only from that card's preceding handoff run.
    """
    members = [lineage] + [kb._json_dict(r[0])["card"] for r in conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'review_member'", (lineage,),
    )]
    marks = ",".join("?" for _ in members)
    rows = conn.execute(
        "SELECT e.task_id, e.kind, e.run_id, r.metadata FROM task_events e "
        "LEFT JOIN task_runs r ON e.kind = 'review_requested' AND r.id = e.run_id AND r.task_id = e.task_id "
        f"WHERE e.task_id IN ({marks}) AND e.kind IN "
        "('review_requested', 'changes_requested', 'review_approved', 'completed', 'review_reopened') ORDER BY e.id",
        members,
    )
    pending, hashes, seen = {}, [], set()
    for tid, kind, run, metadata in rows:
        if kind == "review_requested":
            pending[tid] = candidate(kb._json_dict(metadata))
        elif kind == "changes_requested":
            if run is not None and (tid, run) in seen:
                continue
            seen.add((tid, run))
            hashes.append(pending.pop(tid, "unverified"))
        elif kind == "review_reopened":
            pending.pop(tid, None)
        elif kind == "review_approved" or tid in pending:
            # Legacy approval: completion of an outstanding review. Ordinary
            # implementation completion that releases a child is NOT a verdict.
            hashes.clear()
            pending.pop(tid, None)
    return hashes, pending


def validate_handoff(conn, lineage, tid, metadata):
    state, card = phase(conn, lineage)
    if state is None:
        return None
    if state != "review_replacement" or card != tid:
        return HELD
    digest = candidate(metadata or {})
    hashes, _ = rejected(conn, lineage)
    if digest == "unverified" or any(h.startswith(digest) or digest.startswith(h) for h in hashes):
        return "A clean replacement requires a new candidate_sha256, candidate_zip_sha256 or commit"
    return None


def record_handoff(conn, lineage, tid):
    if lineage != tid and root(conn, tid) == tid:
        # Both directions stay indexed by task_id and survive unlink/archive.
        kb._append_event(conn, tid, "review_for", {"root": lineage})
        kb._append_event(conn, lineage, "review_member", {"card": tid})
    if phase(conn, lineage)[0] == "review_replacement":
        kb._append_event(conn, lineage, "replacement_submitted", {"card": tid})


def stop_reason(conn, tid, defect):
    lineage = root(conn, tid)
    hashes, pending = rejected(conn, lineage)
    hashes.append(pending.get(tid, "unverified"))
    if len(hashes) < LIMIT and phase(conn, lineage)[0] is None:
        return None
    rounds = ", ".join(f"R{i} {digest}" for i, digest in enumerate(hashes, 1))
    return (f"Design stop after {len(hashes)} failed reviews. Rejected: {rounds}. "
            f"Unresolved defect class: {defect.rstrip('.')}. Preserve all rounds; "
            f"do not patch the rejected design. {HELD}.")
