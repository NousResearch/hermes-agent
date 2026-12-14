"""Measure resume reads on synthetic SQLite rows. Run with PYTHONPATH set to the tree under test."""
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

from persistence_assembly import open_persistence, profile_scope
from tui_gateway.resume import read_history

CASES = {"burst250": 250, "burst500": 500, "burst1000": 1000, "alternating": 10000}


def build(home: Path):
    home.mkdir(parents=True, exist_ok=False)
    open_persistence(profile_scope(home=home), eager=True).close()
    with sqlite3.connect(home / "state.db") as db:
        for key, n in CASES.items():
            db.execute("INSERT INTO sessions(id, source, started_at) VALUES (?, 'cli', 1)", (key,))
            db.executemany(
                "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                ((key, "assistant" if key == "alternating" and i % 2 else "user", f"row {i}", i + 2)
                 for i in range(n)),
            )


def measure(home: Path):
    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        for key, n in CASES.items():
            start = time.perf_counter()
            result = read_history(store, key, omit_messages=False)
            ms = 1000 * (time.perf_counter() - start)
            if len(result[1]) != n:
                raise ValueError((key, len(result[1]), n))
            digest = hashlib.sha256(json.dumps(result).encode()).hexdigest()
            print(json.dumps([key, ms, digest]))
    finally:
        store.close()


if __name__ == "__main__":
    {"build": build, "measure": measure}[sys.argv[1]](Path(sys.argv[2]).resolve())
