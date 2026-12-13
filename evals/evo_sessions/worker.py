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


def route_reader(db: Path, order: str):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from hermes_cli.web_routers.sessions import _session_db_path_for_profile, list_router

    if not db.is_file() or _session_db_path_for_profile(None).resolve() != db.resolve():
        raise ValueError("Expected the isolated fixture state.db")
    app = FastAPI()
    app.include_router(list_router)
    client = TestClient(app)
    url = f"/api/sessions?limit=40&order={order}&exclude_sources=cron"

    def read():
        response = client.get(url)
        response.raise_for_status()
        return response.content

    return read


def main():
    db, n = Path(sys.argv[1]), int(sys.argv[2])
    order = sys.argv[3] if len(sys.argv) > 3 else ""
    read = route_reader(db, order) if order else lambda: request(db)
    out = read()  # warm imports + page cache
    durs = []
    digest = hashlib.sha256()
    for _ in range(n):
        t = time.perf_counter()
        out = read()
        durs.append((time.perf_counter() - t) * 1000)
        if order:
            out = json.loads(out)
            if out["storage"] or not out["sessions"]:
                raise ValueError("unreadable or empty fixture")
        digest.update(json.dumps(out, sort_keys=True, default=str).encode())
    rows = out["sessions" if order else "recent"]
    print(json.dumps({"durations_ms": durs, "digest": digest.hexdigest(), "rows": len(rows), "total": out["total"]}))


if __name__ == "__main__":
    main()
