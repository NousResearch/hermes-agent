"""Replay a board's completed cards through the load-path gate (read-only).

    python evals/kanban_load_path_replay.py ~/.hermes/kanban/boards/riostack/kanban.db

For every ``done`` card with a completed run it reads the card's body,
workspace and run metadata, runs the same verification ``kanban_complete`` now
runs, and prints the verdict.  Nothing is written to the board: this is the
evidence that the gate refuses the claims that were never in the loaded tree
and leaves ordinary code cards alone.

``--expect-refused t_x,t_y`` and ``--expect-landed t_a,t_b`` make it a check
script: it exits 1 when an expectation is violated.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hermes_cli.kanban_load_path import claims_from, verify


def rows(db: Path, ids: list[str] | None, limit: int):
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    sql = """
        SELECT t.id, t.title, t.body, t.workspace_path, r.metadata, r.summary
          FROM tasks t JOIN task_runs r ON r.task_id = t.id AND r.outcome = 'completed'
         WHERE t.status = 'done'
    """
    params: list = []
    if ids:
        sql += f" AND t.id IN ({','.join('?' * len(ids))})"
        params = list(ids)
    sql += " ORDER BY t.completed_at DESC"
    if not ids:
        sql += f" LIMIT {int(limit)}"
    return conn.execute(sql, params).fetchall()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("db", type=Path)
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--expect-refused", default="")
    ap.add_argument("--expect-landed", default="")
    args = ap.parse_args(argv)

    ids = [i.strip() for i in args.ids.split(",") if i.strip()] or None
    expect_refused = {i.strip() for i in args.expect_refused.split(",") if i.strip()}
    expect_landed = {i.strip() for i in args.expect_landed.split(",") if i.strip()}

    verdicts: dict[str, bool] = {}
    print(f"{'card':<12} {'claims':<26} {'verdict':<8} reason")
    for row in rows(args.db, ids, args.limit):
        metadata = json.loads(row["metadata"]) if row["metadata"] else {}
        verdict = verify(workspace=row["workspace_path"], body=row["body"], metadata=metadata)
        claims = claims_from(metadata)
        verdicts[row["id"]] = verdict.ok
        claim_text = ", ".join(c.value[:18] for c in claims) or "—"
        state = "landed" if verdict.ok else "REFUSED"
        reason = "" if verdict.ok else verdict.refusals[0][:150]
        print(f"{row['id']:<12} {claim_text[:26]:<26} {state:<8} {reason}")
        if not claims:
            print(f"{'':<12} {'':<26} {'':<8} (no structural claim: not gated)")

    failures = [
        f"{tid}: expected refused, got landed" for tid in expect_refused if verdicts.get(tid) is not False
    ] + [
        f"{tid}: expected landed, got refused" for tid in expect_landed if verdicts.get(tid) is not True
    ]
    for failure in failures:
        print("EXPECTATION FAILED:", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
