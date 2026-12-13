"""Composite session-store benchmark, not the latency of one desktop HTTP request.

Each repetition opens a read-only handle, lists both recent and created windows with pins,
counts total and by source, and closes. The digest covers every timed repetition. Prints JSON {durations_ms, digest}.
usage: python worker.py DB REQUESTS
"""
import hashlib
import json
import sys
import time
from pathlib import Path


def request(db: Path):
    from persistence.conversation.sessions import SessionCountQuery, SessionOrder, SessionQuery, SessionWindow
    from persistence_assembly import open_persistence_reader

    with open_persistence_reader(db) as store:
        q = SessionQuery(order=SessionOrder.LAST_ACTIVE, include_pinned=True)
        rows = [e.as_list_row() for e in store.sessions.list_sessions(q, SessionWindow(limit=40), compact_rows=True)]
        created = [e.as_list_row() for e in store.sessions.list_sessions(
            SessionQuery(include_pinned=True), SessionWindow(limit=40), compact_rows=True)]
        total = store.sessions.count_sessions(SessionCountQuery(exclude_children=True))
        by_source = dict(store.sessions.count_by_source(exclude_children=True))
    return {"recent": rows, "created": created, "total": total, "by_source": by_source}


def main():
    db, n = Path(sys.argv[1]), int(sys.argv[2])
    out = request(db)  # warm imports + page cache
    durs = []
    digest = hashlib.sha256()
    for _ in range(n):
        t = time.perf_counter()
        out = request(db)
        durs.append((time.perf_counter() - t) * 1000)
        digest.update(json.dumps(out, sort_keys=True, default=str).encode())
    print(json.dumps({"durations_ms": durs, "digest": digest.hexdigest(), "rows": len(out["recent"]), "total": out["total"]}))


if __name__ == "__main__":
    main()
