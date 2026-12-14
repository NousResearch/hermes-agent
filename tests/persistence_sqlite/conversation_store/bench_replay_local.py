"""Private replay of active rows. Print only aggregate measurements."""

import argparse
import gc
import importlib.util
import json
import logging
import random
import sqlite3
import statistics
import time
from contextlib import closing
from pathlib import Path

from persistence.sqlite.conversation._store import messages as head


def replay(base, db, limit, repeats, control, fetch=False, model=False):
    if limit < 1 or repeats < 1:
        raise ValueError("Positive limits required")
    logging.disable(logging.CRITICAL)
    spec = importlib.util.spec_from_file_location(
        "before", base / "persistence/sqlite/conversation/_store/messages.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load baseline")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    if control:
        old = head
    if old._CONVERSATION_ROW_COLUMNS != head._CONVERSATION_ROW_COLUMNS:
        raise ValueError("Incompatible columns")

    def decode(mod, rows):
        return mod._rows_to_conversation(
            None,
            rows,
            session_id="fixture",
            include_ancestors=not model,
            repair_alternation=model,
            include_row_ids=not model,
        )

    rng = random.Random(49)
    groups = {}
    sums = [[], []]
    paired = []
    count = users = burst = longest = 0
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        parents = dict(conn.execute("SELECT id, parent_session_id FROM sessions"))
        sessions = conn.execute(
            "SELECT id FROM sessions WHERE source NOT IN ('cron','subagent') AND message_count BETWEEN 4 AND 500 ORDER BY started_at DESC, id LIMIT ?",
            (limit,),
        ).fetchall()
        sql = (
            "SELECT " + head._CONVERSATION_ROW_COLUMNS
            + " FROM messages WHERE session_id=? AND active=1 ORDER BY id"
        )
        for session in sessions:
            params = (session[0],)
            rows = conn.execute(sql, params).fetchall()
            if not rows:
                continue
            # Include insertion order in the comparison; never log either transcript.
            if json.dumps(decode(old, rows)) != json.dumps(decode(head, rows)):
                raise ValueError("projection mismatch")
            key = session[0]
            path = {}
            while parents.get(key) and key not in path:
                path[key] = len(path)
                key = parents[key]
            if key in path:
                key = min(list(path)[path[key] :])
            groups.setdefault(key, []).append(len(paired))
            count += len(rows)
            streak = high = 0
            for row in rows:
                if row["role"] == "user":
                    streak += 1
                    users += 1
                    high = max(high, streak)
                if row["role"] == "assistant" and (row["content"] or row["tool_calls"]):
                    streak = 0
            burst += high >= 2
            longest = max(longest, high)
            times = [[], []]
            orders = [(0, 1), (1, 0)] * repeats
            rng.shuffle(orders)
            gc.disable()
            try:
                for order in orders:
                    for arm in order:
                        mod = (old, head)[arm]
                        start = time.process_time_ns()
                        decode(mod, conn.execute(sql, params).fetchall() if fetch else rows)
                        times[arm].append(time.process_time_ns() - start)
            finally:
                gc.enable()
            for arm in range(2):
                sums[arm].append(statistics.median(times[arm]))
            paired.append(sums[0][-1] / sums[1][-1])
    if not paired:
        raise ValueError("No eligible sessions")
    print(
        "sessions rows users burst_sessions max_streak",
        len(paired),
        count,
        users,
        burst,
        longest,
    )
    print(
        "ms",
        *[sum(s) / 1e6 for s in sums],
        "wins",
        sum(r > 1 for r in paired),
        "median ratio",
        statistics.median(paired),
    )
    print("families", len(groups))
    families = list(groups.values())
    ratios = []
    for _ in range(5000):
        ids = [i for g in rng.choices(families, k=len(families)) for i in g]
        ratios.append(
            100 * (1 - sum(sums[1][i] for i in ids) / sum(sums[0][i] for i in ids))
        )
    print(
        "pooled CPU reduction, family bootstrap sensitivity range",
        100 * (1 - sum(sums[1]) / sum(sums[0])),
        sorted(ratios)[124],
        sorted(ratios)[4874],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "base", type=Path, help="Trusted base worktree; its Python module is executed"
    )
    parser.add_argument("--control", action="store_true", help="Compare head to itself")
    parser.add_argument("--fetch", action="store_true", help="Include warm SQLite SELECT and materialization")
    parser.add_argument("--model", action="store_true", help="Use alternation repair and snapshot digests")
    parser.add_argument("db", type=Path)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    replay(**vars(parser.parse_args()))