"""Build a synthetic (public, no user data) state.db shaped like a busy desktop store.

usage: python build_fixture.py OUT_DIR [--sessions N] [--receipts R] [--receipt-kb KB] [--seed S]

Shape knobs (defaults mirror an aggregate-only profile of a real 30k-session store): most rows are
children (compression continuations, delegates), ~2% pinned, local reset lineages whose receipts
carry a large launch request payload.
"""
import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path


def build(out: Path, n: int, receipts: int, receipt_kb: int, seed: int) -> Path:
    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite.conversation._store.local import POLICY_PREFIX
    from persistence.sqlite.conversation._store.sessions import create_session

    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "state.db"
    if path.exists():
        path.unlink()
    holder = StoreHolder(path)
    create_session(holder, "bootstrap", source="cli")
    holder.close()
    conn = sqlite3.connect(path)
    conn.execute("DELETE FROM sessions")
    cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions)")]
    t0 = 1_700_000_000.0
    rows, msgs = [], []
    roots = []
    for i in range(n):
        sid = f"s{i:06d}"
        started = t0 + i * 60 + rng.random()
        kind = rng.random()
        parent, cfg, end_reason, source = None, {"provider": "fixture", "model": "m"}, None, rng.choice(
            ["cli", "cli", "local", "telegram", "cron", "tui"])
        if roots and kind < 0.45:  # delegate child
            parent = rng.choice(roots[-200:])
            cfg["_delegate_from"] = parent
        elif roots and kind < 0.75:  # compression continuation of a recent root/tip
            parent = rng.choice(roots[-50:])
        else:
            roots.append(sid)
        if rng.random() < 0.05:
            cfg["note"] = "path C:\\\\fixture"  # backslash-bearing configs
        cfg["pad"] = "x" * rng.randint(100, 600)
        row = {"id": sid, "source": source, "started_at": started, "model": "m",
               "model_config": json.dumps(cfg), "parent_session_id": parent,
               "message_count": rng.randint(0, 40), "title": None,
               "last_activity_at": started + rng.randint(0, 5000) if rng.random() < 0.7 else None,
               "pinned": 1 if rng.random() < 0.02 else 0, "archived": 1 if rng.random() < 0.05 else 0,
               "hidden": 0, "end_reason": end_reason}
        rows.append(row)
        for j in range(rng.randint(0, 3)):
            msgs.append((sid, "user" if j == 0 else "assistant", f"fixture message {i}-{j}", started + j))
    parents = {r["parent_session_id"] for r in rows if r["parent_session_id"] and "_delegate_from" not in r["model_config"]}
    for r in rows:
        if r["id"] in parents:
            r["end_reason"] = "compression"
    keys = list(rows[0])
    conn.executemany(
        f"INSERT INTO sessions({','.join(keys)}) VALUES({','.join('?' * len(keys))})",
        [tuple(r[k] for k in keys) for r in rows])
    conn.executemany("INSERT INTO messages(session_id, role, content, timestamp) VALUES(?,?,?,?)", msgs)
    # Local reset lineages: owner + 2-4 segments, receipt carries a large request payload.
    local_roots = [r["id"] for r in rows if r["parent_session_id"] is None]
    rng.shuffle(local_roots)
    used = 0
    for k in range(receipts):
        seg = local_roots[used:used + rng.randint(2, 4)]
        used += len(seg)
        if len(seg) < 2:
            break
        for a in seg[:-1]:
            conn.execute("UPDATE sessions SET end_reason='session_reset' WHERE id=?", (a,))
        receipt = {"session_id": seg[0], "lineage": seg, "entry": {"session_id": seg[-1]},
                   "request_json": "r" * (receipt_kb * 1024)}
        conn.execute("INSERT INTO state_meta(key,value) VALUES(?,?)", (POLICY_PREFIX + seg[0], json.dumps(receipt)))
    conn.commit()
    conn.close()
    _ = cols
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sessions", type=int, default=30000)
    ap.add_argument("--receipts", type=int, default=90)
    ap.add_argument("--receipt-kb", type=int, default=130)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(build(Path(a.out), a.sessions, a.receipts, a.receipt_kb, a.seed), file=sys.stderr)
