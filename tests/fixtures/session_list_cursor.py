"""Helpers for the session list cursor route tests."""

import base64
import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager

from starlette.testclient import TestClient

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

T = time.time() + 1000
BASE = 1_780_000_000.0
ONE, MANY, SIDE = "/api/sessions", "/api/profiles/sessions", "/api/profiles/sessions/sidebar"
CHANGES = {ONE: "/api/sessions/changes", MANY: MANY}


def make_homes(monkeypatch):
    from hermes_cli import profiles
    from hermes_cli.web_routers import profiles as routes
    from hermes_constants import get_hermes_home

    root = get_hermes_home()
    found = {"default": root, "worker": root / "profiles" / "worker"}
    for home in found.values():
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: root)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: root / "profiles")
    monkeypatch.setattr(routes, "_SIDEBAR_CACHE_TTL_SECONDS", 0.0)
    routes._sidebar_profile_cache_clear()
    return found


def make_client():
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    http = TestClient(app)
    http.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return http


def make_failing(monkeypatch):
    from hermes_cli.web_routers import profiles as routes
    down, real = set(), routes._open_session_db_at_path

    def opener(db_path, **kw):
        if db_path.parent in down:
            raise sqlite3.OperationalError("disk I/O error")
        return real(db_path, **kw)
    monkeypatch.setattr(routes, "_open_session_db_at_path", opener)
    return down


@contextmanager
def store(home):
    with open_persistence(profile_scope(home=home)) as handle:
        yield handle


def chat(s, sid, at, source="cli", **kw):
    seed_session(s, sid, source, **kw)
    s.messages.append(sid, NewMessage(role="user", content=f"hello {sid}", timestamp=T + at))


def fill(home, prefix="c", n=12, step=1, start=0):
    with store(home) as s:
        for i in range(n):
            chat(s, f"{prefix}{i:02}", start + i * step)


def get(client, path, **params):
    reply = client.get(path, params=params)
    assert reply.status_code == 200, reply.text
    return reply.json()


def ids(rows):
    return [r["id"] for r in rows]


def walk(client, path, limit=3, **params):
    params = {"order": "recent", "limit": limit, **params}
    first = page = get(client, path, cursor_paging=1, **params)
    rows = list(page["sessions"])
    while page["next_cursor"]:
        assert len(rows) < 500, "the walk does not end"
        page = get(client, path, before_cursor=page["next_cursor"], **params)
        assert "changes_token" not in page and page["total"] == first["total"]
        rows += page["sessions"]
    return first, rows


def forge(payload):
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    return f"{body}.{hashlib.blake2b(body.encode(), digest_size=6).hexdigest()}"


def opened(token):
    body = token.split(".")[0]
    return json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))


def imported(home, *rows, source="cli"):
    """``(id, at)`` rows with fixed times, so two profiles can hold the same key."""
    with store(home) as s:
        done = s.maintenance.import_sessions([
            {"id": sid, "source": source, "started_at": BASE + at,
             "messages": [{"role": "user", "content": f"hello {sid}", "timestamp": BASE + at + 5}]} for sid, at in rows])
        assert done.ok, done


def compress(s, parent, child, at, text="summary", n=1, source="cli"):
    s.lineage.publish_compression_child(
        parent, NewSession(session_id=child, source=source, parent_session_id=parent),
        [NewMessage(role="user", content=text, timestamp=at + i) for i in range(n)], require_compression_lease=False)


def third(homes):
    home = homes["default"] / "profiles" / "zeta"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    return {**homes, "zeta": home}


def pairs(rows):
    return [(r["profile"], r["id"]) for r in rows]


def keyed(body):
    return {(r["profile"], r["id"]): (tuple(k), r.get("title"), r["pinned"], r["archived"], r["message_count"])
            for r, k in zip(body["sessions"], body["sort_keys"])}


def merge(held, body, profile=None):
    gone = body["deleted"] if "deleted" in body else [{"profile": profile, "id": i} for i in body["deleted_ids"]]
    for g in gone:
        held.pop((g["profile"], g["id"]), None)
    for row, (at, value) in zip(body["sessions"], keyed(body).items()):
        for sid in row.get("_lineage_ids") or ():
            held.pop((row["profile"], sid), None)
        held[at] = value


def totals(body):
    return dict(body["profile_totals"]) if "profile_totals" in body else {"": body["total"]}


def follow(client, path, token, held, counts=None, **params):
    if counts is not None:
        params["with_totals"] = 1
    while True:
        body = get(client, CHANGES[path], since=token, sort_keys=1, **params)
        assert body["reset"] is False
        merge(held, body, "default")
        if counts is not None and ("profile_totals" in body or "total" in body):
            counts.update(totals(body))
        token = body["next_token"]
        if not body["has_more"]:
            return token
