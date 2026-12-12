"""Microbench of the two idle-wakeup costs named in #168783.

Read-only: the store is opened with mode=ro, so nothing can be written.

    python tools/bench_idle_wakeup.py [--home PATH] [--db PATH] [--scopes N] [--scans N]

Reports, per unit:
  * ProfileScope construction (what the 0.5 s change watcher does per signature)
  * the `loop:` prefix scan that list_active_loops runs per idle tick
  * the single-row revision read that a gate would use instead
"""

from __future__ import annotations

import argparse
import sqlite3
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _scopes(home: Path, n: int) -> list[float]:
    from persistence.core.context import ProfileScope

    times = []
    for i in range(n):
        t0 = time.perf_counter()
        ProfileScope(profile_dir=home, name=f"bench-{i % 4}")
        times.append((time.perf_counter() - t0) * 1000)
    return times


def _scan(conn: sqlite3.Connection, n: int) -> list[float]:
    sql = "SELECT key, value FROM state_meta WHERE key LIKE 'loop:%'"
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        rows = conn.execute(sql).fetchall()
        times.append((time.perf_counter() - t0) * 1000)
    if rows is None:
        raise SystemExit("no rows")
    return times


def _revision_read(conn: sqlite3.Connection, n: int) -> list[float]:
    sql = "SELECT value FROM state_meta WHERE key = 'loops_revision:v1'"
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        conn.execute(sql).fetchone()
        times.append((time.perf_counter() - t0) * 1000)
    return times


def _report(label: str, times: list[float], n_rows: str = "") -> None:
    if not times:
        print(f"{label}: no samples")
        return
    total = sum(times)
    print(
        f"{label}: n={len(times)} total={total:.1f} ms mean={statistics.mean(times):.3f} ms "
        f"median={statistics.median(times):.3f} ms p95={sorted(times)[int(len(times) * 0.95)]:.3f} ms {n_rows}"
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", default=str(Path.home() / "AppData/Local/hermes"))
    ap.add_argument("--db", default="")
    ap.add_argument("--scopes", type=int, default=1000)
    ap.add_argument("--scans", type=int, default=20)
    args = ap.parse_args(argv[1:])

    home = Path(args.home)
    db = Path(args.db) if args.db else home / "state.db"
    print(f"home: {home}\ndb:   {db} ({db.stat().st_size / 1e6:.1f} MB)")

    _report("ProfileScope x" + str(args.scopes), _scopes(home, args.scopes))

    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=10)
    try:
        total_rows = conn.execute("SELECT COUNT(*) FROM state_meta").fetchone()[0]
        loop_rows = conn.execute(
            "SELECT COUNT(*) FROM state_meta WHERE key LIKE 'loop:%'"
        ).fetchone()[0]
        _report(
            f"loop prefix scan x{args.scans}", _scan(conn, args.scans), f"(state_meta={total_rows} loop_rows={loop_rows})"
        )
        _report(f"revision read x{args.scans}", _revision_read(conn, args.scans))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
