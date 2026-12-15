"""Resume decoding benchmark: real ``read_history`` timings plus a paired decoder A/B on stored rows.

Run every step through the tree under test's ``scripts/run-in-hermes-env`` (it puts that checkout first on the
import path, overriding ``PYTHONPATH``) with an isolated ``HOME``; this file may live outside that checkout:

    run-in-hermes-env python resume.py build NEW_DIR        # once: burst stress, long alternating, 500 short sessions
    taskset -c N run-in-hermes-env python resume.py measure NEW_DIR      # base and head checkouts, interleave AB/BA
    taskset -c N run-in-hermes-env python resume.py replay BASE_TREE HEAD_TREE NEW_DIR/state.db [--fetch] [--model]

``measure`` prints one JSON line per case (ms and a full-result hash, which must match across trees).
``replay`` loads the row decoder from BASE_TREE and HEAD_TREE by file path (its imports resolve against the running
checkout), decodes each short session's active rows with both, checks the ordered projections match, and reports CPU
time; ``--fetch`` includes the warm SELECT, ``--model`` decodes the model-history projection instead of the display
one, ``--control`` compares HEAD_TREE with itself (A/A). Only aggregates are printed, so ``replay`` is safe to point
at a private state.db; both trees' decoder modules are executed.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import logging
import random
import sqlite3
import statistics
import time
from contextlib import closing
from pathlib import Path

STRESS = {"burst250": 250, "burst500": 500, "burst1000": 1000, "alternating": 10000}
SHORT_SESSIONS, SHORT_ROWS = 500, 8


def build(home: Path):
    from persistence_assembly import open_persistence, profile_scope
    home.mkdir(parents=True, exist_ok=False)
    open_persistence(profile_scope(home=home), eager=True).close()
    with sqlite3.connect(home / "state.db") as db:
        def add(key, roles, text, started):
            db.execute("INSERT INTO sessions(id, source, started_at) VALUES (?, 'cli', ?)", (key, started))
            db.executemany("INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                           ((key, role, text(i), i + 2) for i, role in enumerate(roles)))
        for key, n in STRESS.items():
            add(key, ["assistant" if key == "alternating" and i % 2 else "user" for i in range(n)], "row {}".format, 1)
        for s in range(SHORT_SESSIONS):
            add(f"short{s}", ["assistant" if i % 2 else "user" for i in range(SHORT_ROWS)],
                lambda i: ("answer " * 55 if i % 2 else "explain item ") + str(i), 2 + s)
        db.execute("UPDATE sessions SET message_count = (SELECT count(*) FROM messages m WHERE m.session_id = sessions.id)")


def measure(home: Path):
    from persistence_assembly import open_persistence, profile_scope
    from tui_gateway.resume import read_history
    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        read_history(store, "short1", omit_messages=False)  # lazy imports and first-read setup stay out of timings
        for key, n, reads in [*((k, n, 1) for k, n in STRESS.items()), ("short0", SHORT_ROWS, 50)]:
            start = time.perf_counter()
            for _ in range(reads):
                result = read_history(store, key, omit_messages=False)
            ms = 1000 * (time.perf_counter() - start) / reads
            if len(result[1]) != n:
                raise ValueError((key, len(result[1]), n))
            print(json.dumps([key, ms, hashlib.sha256(json.dumps(result).encode()).hexdigest()]))
    finally:
        store.close()


def _decoder(tree: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, tree / "persistence/sqlite/conversation/_store/messages.py")
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load the decoder from {tree}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay(base: Path, head_tree: Path, db: Path, limit=500, repeats=6, control=False, fetch=False, model=False):
    logging.disable(logging.CRITICAL)
    head = _decoder(head_tree, "head_decoder")
    old = head if control else _decoder(base, "base_decoder")
    if old._CONVERSATION_ROW_COLUMNS != head._CONVERSATION_ROW_COLUMNS:
        raise ValueError("Incompatible columns")

    def decode(mod, rows):  # the two projections get_resume_conversations builds
        return mod._rows_to_conversation(None, rows, session_id="fixture", include_ancestors=not model,
                                         repair_alternation=model, include_row_ids=True, include_summary_markers=model)

    rng, sums = random.Random(49), ([], [])
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        sessions = conn.execute("SELECT id FROM sessions WHERE source NOT IN ('cron','subagent') AND message_count "
                                "BETWEEN 4 AND 500 ORDER BY started_at DESC, id LIMIT ?", (limit,)).fetchall()
        sql = f"SELECT {head._CONVERSATION_ROW_COLUMNS} FROM messages WHERE session_id=? AND active=1 ORDER BY id"
        for (session,) in sessions:
            rows = conn.execute(sql, (session,)).fetchall()
            if not rows:
                continue
            if json.dumps(decode(old, rows)) != json.dumps(decode(head, rows)):  # ordered; never log either side
                raise ValueError("projection mismatch")
            times = ([], [])
            orders = [(0, 1), (1, 0)] * repeats
            rng.shuffle(orders)
            gc.disable()
            try:
                for arm in (a for order in orders for a in order):
                    start = time.process_time_ns()
                    decode((old, head)[arm], conn.execute(sql, (session,)).fetchall() if fetch else rows)
                    times[arm].append(time.process_time_ns() - start)
            finally:
                gc.enable()
            for arm in (0, 1):
                sums[arm].append(statistics.median(times[arm]))
    if not sums[0]:
        raise ValueError("No eligible sessions")
    ratios = [a / b for a, b in zip(*sums)]
    print(json.dumps({"sessions": len(ratios), "base_ms": sum(sums[0]) / 1e6, "head_ms": sum(sums[1]) / 1e6,
                      "pooled_speedup": sum(sums[0]) / sum(sums[1]), "median_session_speedup": statistics.median(ratios),
                      "sessions_faster": sum(r > 1 for r in ratios)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("build", "measure"):
        sub.add_parser(name).add_argument("home", type=Path)
    rp = sub.add_parser("replay")
    rp.add_argument("base", type=Path, help="Trusted base checkout; its decoder module is executed")
    rp.add_argument("head_tree", type=Path, help="Trusted head checkout; its decoder module is executed")
    rp.add_argument("db", type=Path)
    rp.add_argument("--limit", type=int, default=500)
    rp.add_argument("--repeats", type=int, default=6)
    for flag in ("control", "fetch", "model"):
        rp.add_argument(f"--{flag}", action="store_true")
    args = vars(parser.parse_args())
    cmd = args.pop("cmd")
    if cmd == "replay":
        if args["limit"] < 1 or args["repeats"] < 1:
            parser.error("--limit and --repeats must be positive")
        replay(**args)
    else:
        {"build": build, "measure": measure}[cmd](args["home"].resolve())
