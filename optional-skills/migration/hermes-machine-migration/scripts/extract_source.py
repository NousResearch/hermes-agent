#!/usr/bin/env python3
"""Source-side: extract selected Hermes sessions from state.db into a small carrier db.

Deterministic and read-only on the source. Run on the SOURCE machine, then copy the
carrier over to the target. Always creates all four carrier tables (even when empty)
so migrate_target.py never hits a missing-table crash.

Usage:
  extract_source.py --db <state.db> --out carrier.db --by-cwd <folder>
  extract_source.py --db <state.db> --out carrier.db --ids <sid> [<sid> ...]

Pulls sessions + messages + referenced system_prompts (FK) + state_meta receipts.
Migrates the full cwd set including subagent runs (Desktop filters those from view).
"""
import argparse
import os
import sqlite3

BACKSLASH = chr(92)


def create_table(sc, cc, table):
    row = sc.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    if row and row[0]:
        cc.execute(row[0])


def insert_rows(sc, cc, table, where, params):
    cols = [r[1] for r in sc.execute(f"PRAGMA table_info({table})")]
    rows = sc.execute(f"SELECT * FROM {table} WHERE {where}", params).fetchall()
    if rows:
        placeholders = ",".join("?" * len(cols))
        collist = ",".join(cols)
        cc.executemany(
            f"INSERT INTO {table} ({collist}) VALUES ({placeholders})", rows
        )
    return len(rows)


def select_ids(sc, ids, by_cwd):
    if ids:
        placeholders = ",".join("?" * len(ids))
        return [r[0] for r in sc.execute(
            f"SELECT id FROM sessions WHERE id IN ({placeholders})", ids)]
    if by_cwd is not None:
        root = by_cwd.rstrip("/").rstrip(BACKSLASH)
        return [r[0] for r in sc.execute(
            "SELECT id FROM sessions WHERE cwd=? OR cwd LIKE ? OR cwd LIKE ?",
            (root, root + "/%", root + BACKSLASH + "%"))]
    raise SystemExit("need --ids or --by-cwd")


def build_carrier(src_path, out_path, ids, by_cwd):
    if os.path.exists(out_path):
        os.remove(out_path)
    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    car = sqlite3.connect(out_path)
    sc, cc = src.cursor(), car.cursor()

    sids = select_ids(sc, ids, by_cwd)
    if not sids:
        raise SystemExit("no sessions matched")
    print(f"selected sessions: {len(sids)}")

    for table in ("sessions", "messages", "system_prompts", "state_meta"):
        create_table(sc, cc, table)

    placeholders = ",".join("?" * len(sids))
    n_sessions = insert_rows(sc, cc, "sessions", f"id IN ({placeholders})", sids)
    n_messages = insert_rows(sc, cc, "messages", f"session_id IN ({placeholders})", sids)

    hashes = [r[0] for r in sc.execute(
        f"SELECT DISTINCT system_prompt_hash FROM sessions WHERE id IN ({placeholders})",
        sids) if r[0]]
    n_sp = 0
    for h in hashes:
        n_sp += insert_rows(sc, cc, "system_prompts", "hash=?", (h,))

    meta_keys = []
    for s in sids:
        meta_keys += ["gateway.local_policy.v1:" + s,
                     "gateway.local_legacy.v1:" + s,
                     "gateway.prompts.v1." + s]
    placeholders_k = ",".join("?" * len(meta_keys))
    n_meta = insert_rows(sc, cc, "state_meta", f"key IN ({placeholders_k})", meta_keys)

    car.commit()
    size = os.path.getsize(out_path)
    print(f"carrier: sessions={n_sessions} messages={n_messages} system_prompts={n_sp} state_meta={n_meta} size={size}")
    src.close()
    car.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--by-cwd", default=None,
                    help="sessions whose cwd is this folder or under it")
    args = ap.parse_args()
    build_carrier(args.db, args.out, args.ids, args.by_cwd)


if __name__ == "__main__":
    main()
