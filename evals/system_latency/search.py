"""Paired SQLite session listing replay. Run with provisioned Python and two checkout paths."""

import argparse
import hashlib
import json
import os
import resource
import shutil
import sqlite3
import statistics as st
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from contextlib import closing


def seed(db, n, step):
    rows = []
    for i in range(n):
        stamp = 1765000000 + i
        sid = f"cli-{i:06d}"
        title = f"Report {i:06d}" if i % 29 else f"Metrics-Plan {i:06d}"
        compressed = i % step == 0
        rows.append(
            (
                sid,
                "cli",
                title,
                stamp,
                None,
                "compression" if compressed else None,
                i % 37 == 2,
                i % 41 == 3,
                "a" if i % 3 else "b",
            )
        )
        if compressed:
            rows.append(
                (
                    sid + "-tip",
                    "cli",
                    f"Detail.Tip {i:06d}",
                    stamp + 100000,
                    sid,
                    None,
                    0,
                    0,
                    rows[-1][-1],
                )
            )
    with closing(sqlite3.connect(db)) as c, c:
        c.executemany(
            "INSERT INTO sessions (id, source, title, started_at, parent_session_id, end_reason, archived, hidden, session_key) VALUES (?,?,?,?,?,?,?,?,?)",
            rows,
        )
        c.executemany(
            "INSERT INTO messages (session_id, role, timestamp, content) VALUES (?,'user',?,?)",
            [(r[0], r[3] + 1, "Preview " + r[0]) for r in rows if r[0].endswith("0") or r[4]],
        )


def run(root, seedpath, make, n, step, repeat):
    sys.path.insert(0, str(root))
    from persistence_assembly import open_persistence, profile_scope

    # Never seed or replace a real profile, even when invoked directly as a worker.
    home = Path.home() / "profile"
    if os.environ.get("HERMES_HOME") != str(home):
        raise RuntimeError("Run the benchmark driver with two checkout paths")
    home.mkdir()
    scope = profile_scope(home=home)
    path = scope.profile_dir / "state.db"
    if make:
        with open_persistence(scope, eager=True):
            pass
        seed(path, n, step)
        shutil.copyfile(path, seedpath)
        return
    shutil.copyfile(seedpath, path)
    with open_persistence(scope, eager=True) as store:
        results = measure(store.sessions, repeat)
    print(
        json.dumps(
            dict(
                sqlite=sqlite3.sqlite_version,
                python=sys.version.split()[0],
                results=results,
                process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    )


def measure(repo, repeat):
    from persistence.conversation.sessions import (
        SessionOrder,
        SessionQuery,
        SessionWindow,
    )

    window = SessionWindow(limit=20)
    cases = (
        ("search", "metricsplan", None),
        ("id", None, "0012"),
        ("both", "detailtip", "cli-000"),
        ("miss", "no-such-match", None),
        ("browse", None, None),
    )
    results = {}
    for name, text, identity in cases:
        query = SessionQuery(
            order=SessionOrder.LAST_ACTIVE, session_key="a", search_text=text, id_query=identity
        )

        def read():
            return repo.list_sessions(query, window, compact_rows=True, include_preview=True)

        t = time.perf_counter_ns()
        rows = read()
        first = (time.perf_counter_ns() - t) / 1e6
        assert (len(rows) > 0) == (name != "miss"), (name, len(rows))
        assert all(r.as_list_row()["session_key"] == "a" for r in rows)
        ts = []
        cpu = []
        for _ in range(repeat):
            t = time.perf_counter_ns()
            start_cpu = time.thread_time_ns()
            value = read()
            cpu.append((time.thread_time_ns() - start_cpu) / 1e6)
            ts.append((time.perf_counter_ns() - t) / 1e6)
            assert value == rows
        tracemalloc.start()
        peak_rows = read()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert rows == peak_rows
        results[name] = dict(
            sha256=(len(rows), hashlib.sha256(repr(rows).encode()).hexdigest()),
            ms=ts,
            median=st.median(ts),
            first_ms=first,
            cpu=cpu,
            cpu_median=st.median(cpu),
            peak_bytes=peak,
        )
    return results


def driver(a):
    roots = [p.resolve() for p in a.roots]
    expected = None
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(-1, a.pairs):
            for j in range(1 if i < 0 else len(roots)):
                idx = (len(roots) - 1 - j) if i % 2 and i >= 0 else j
                path = roots[idx]
                assert (path / "persistence_assembly.py").is_file()
                with tempfile.TemporaryDirectory() as home:
                    env = dict(
                        HOME=home,
                        HERMES_HOME=home + "/profile",
                        HERMES_RUNTIME_DIR=home + "/runtime",
                        PATH=os.environ["PATH"],
                        LANG="C.UTF-8",
                        TZ="UTC",
                        PYTHONHASHSEED="0",
                    )
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        str(path),
                        "--worker",
                        tmp + "/seed.db",
                        "--size",
                        str(a.size),
                        "--step",
                        str(a.step),
                        "--repeat",
                        str(a.repeat),
                    ]
                    if i < 0:
                        cmd.append("--make")
                    raw = subprocess.check_output(cmd, cwd=home, env=env, text=True, timeout=300)
                    if i >= 0:
                        result = json.loads(raw.splitlines()[-1])
                        summary = {k: v["sha256"] for k, v in result["results"].items()}
                        if i == j == 0:
                            expected = summary
                        assert expected == summary, (expected, summary)
                        print(
                            json.dumps(
                                dict(
                                    root=path.name,
                                    arm=idx,
                                    pair=i,
                                    size=a.size,
                                    step=a.step,
                                    **result,
                                )
                            ),
                            flush=True,
                        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--worker", type=Path)
    p.add_argument("--make", action="store_true")
    p.add_argument("--pairs", type=int, default=7)
    p.add_argument("--size", type=int, default=5000)
    p.add_argument("--step", type=int, default=50)
    p.add_argument("--repeat", type=int, default=5)
    a = p.parse_args()
    if a.worker:
        run(a.roots[0], a.worker, a.make, a.size, a.step, a.repeat)
    else:
        driver(a)
