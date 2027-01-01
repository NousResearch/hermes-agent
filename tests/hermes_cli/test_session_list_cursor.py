"""Cursor paging and change reads on the session list routes."""

import base64
import hashlib
import json
import os
import shutil
import sqlite3
import time
from contextlib import contextmanager

import pytest
from starlette.testclient import TestClient

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import close_stores_under, open_persistence, open_store_admin, profile_scope
from tests.fixtures.storage_seed import seed_admission, seed_session

T = time.time() + 1000
ONE, MANY, SIDE = "/api/sessions", "/api/profiles/sessions", "/api/profiles/sessions/sidebar"
CHANGES = {ONE: "/api/sessions/changes", MANY: MANY}


@pytest.fixture
def homes(monkeypatch, _isolate_hermes_home):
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


@pytest.fixture
def client(homes):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    http = TestClient(app)
    http.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return http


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
        page = get(client, path, before_cursor=page["next_cursor"], **params)
        assert "changes_token" not in page and page["total"] == first["total"]
        rows += page["sessions"]
    return first, rows


def catch_up(client, path, token, **params):
    changed, gone = {}, set()
    while True:
        body = get(client, CHANGES[path], since=token, **params)
        assert body["reset"] is False
        for sid in body["deleted_ids"]:
            changed.pop(sid, None)
            gone.add(sid)
        for row in body["sessions"]:
            changed[row["id"]] = row
        token = body["next_token"]
        if not body["has_more"]:
            return changed, gone, token


def forge(payload):
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    return f"{body}.{hashlib.blake2b(body.encode(), digest_size=6).hexdigest()}"


def opened(token):
    body = token.split(".")[0]
    return json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))


@pytest.mark.parametrize("path", [ONE, MANY])
def test_every_filter_pages_like_the_offset_list(client, homes, path):
    with store(homes["default"]) as s:
        for i in range(16):
            chat(s, f"c{i:02}", i // 2, ("cli", "cron", "telegram", "tool")[i % 4], cwd="/w/x" if i % 3 else "/y",
                 title=f"plan {i % 7}x{i}", archived=i % 5 == 0 or None, pinned=i in (1, 6) or None)
        seed_session(s, "empty", "cli")
        chat(s, "local-run", 4, "oneshot")
        seed_admission(s, "local-run", "r1", "terminal", "completed")
    cases = [{}, {"archived": "only"}, {"archived": "include"}, {"source": "cron"}, {"sources": "cli,tool"},
             {"exclude_sources": "cron"}, {"min_messages": 1}, {"include_internal": 1}, {"full": 1}]
    cases += [{"cwd_prefix": "/w"}] if path == ONE else [
        {"search": "plan"}, {"active_before": T + 5}, {"max_messages": 1}, {"exclude_pinned": 1},
        {"profile": "default"}]
    for case in cases:
        old = get(client, path, order="recent", limit=100, **case)
        first, rows = walk(client, path, **case)
        assert first["total"] == old["total"], case
        assert sorted(ids(rows)) == sorted(ids(old["sessions"])), case
        by_id = {r["id"]: r for r in old["sessions"]}
        assert all(r == by_id[r["id"]] for r in rows), case


@pytest.mark.parametrize("path", [ONE, MANY])
def test_created_order_and_ties(client, homes, path):
    with store(homes["default"]) as s:
        s.maintenance.import_sessions([
            {"id": f"t{i}", "source": "cli", "started_at": 1_780_000_000.0,
             "messages": [{"role": "user", "content": "x", "timestamp": 1_780_000_050.0}]} for i in range(8)])
    for order in ("recent", "created"):
        assert ids(walk(client, path, order=order)[1]) == [f"t{i}" for i in reversed(range(8))]
        assert get(client, path, order=order, limit=8, cursor_paging=1)["next_cursor"] is None


@pytest.mark.parametrize("path", [ONE, MANY])
def test_bad_cursors_and_tokens_are_400(client, homes, path):
    fill(homes["default"])
    fill(homes["worker"], "w")
    base = {"order": "recent", "limit": 3, "profile": "default"}
    first = get(client, path, cursor_paging=1, offset=0, **base)
    cursor, token = first["next_cursor"], first["changes_token"]
    good = opened(cursor)
    bad = ["", "x", "a.b", cursor[:-1] + ("0" if cursor[-1] != "0" else "1"), token, forge({**good, "pad": "a" * 40000}),
           forge([1]), forge({"k": good["k"]}), forge({**good, "f": 5})]
    if path == ONE:
        bad += [forge({**good, "a": [1e300, 0, "x"]}), forge({**good, "a": ["1", 0, "x"]}),
                forge({**good, "a": [1, 0, "\ud800"]}), forge({**good, "t": -1}), forge({**good, "a": [10 ** 400, 0, "x"]})]
    else:
        bad += [forge({**good, "p": {"default": [7, 1]}}), forge({**good, "p": {"default": [[1], 1]}}),
                forge({**good, "p": []})]
    for value in bad:
        assert client.get(path, params={**base, "before_cursor": value}).status_code == 400, value[:40]
    for other in ({"offset": 3}, {"limit": 0}, {"archived": "only"}, {"profile": "worker"}, {"order": "created"},
                  {"source": "cli"}):
        assert client.get(path, params={**base, "before_cursor": cursor, **other}).status_code == 400, other
    assert client.get(path, params={**base, "cursor_paging": 1, "offset": 2}).status_code == 400
    ask = {"limit": 3, "profile": "default"}
    for value in ("", "junk", cursor, forge({"k": opened(token)["k"], "f": "ab", "m": [1], "p": {"a": [1]}})):
        assert client.get(CHANGES[path], params={**ask, "since": value}).status_code == 400
    for other in ({"archived": "include"}, {"profile": "worker"}, {"min_messages": 2}):
        body = get(client, CHANGES[path], **{**ask, "since": token, **other})
        assert body["reset"] is True and body["next_token"] is None and body["sessions"] == []


@pytest.mark.parametrize("path", [ONE, MANY])
def test_changes_cover_what_happened(client, homes, path):
    fill(homes["default"], n=8)
    with store(homes["default"]) as s:
        chat(s, "arch", 1, archived=True)
        chat(s, "local-run", 1, "oneshot")
        seed_admission(s, "local-run", "r1", "terminal", "completed")
    token = get(client, path, cursor_paging=1, order="recent", profile="default")["changes_token"]
    idle = get(client, CHANGES[path], since=token, profile="default")
    assert (idle["sessions"], idle["deleted_ids"], idle["next_token"], idle["has_more"]) == ([], [], token, False)
    with store(homes["default"]) as s:
        chat(s, "new", 50)
        chat(s, "kb", 50, "kanban")
        s.sessions.set_title("c00", "renamed")
        s.sessions.set_archived("c01", True)
        s.sessions.set_archived("arch", False)
        s.sessions.set_pinned("c02", True)
        s.sessions.delete("c03", media_root=str(homes["default"] / "media"))
        s.lineage.publish_compression_child(
            "c04", NewSession(session_id="c04b", source="cli", parent_session_id="c04"),
            [NewMessage(role="user", content="sum", timestamp=T + 60)], require_compression_lease=False)
        seed_admission(s, "local-run", "r2", "terminal", "completed")
    changed, gone, after = catch_up(client, path, token, profile="default", limit=2)
    assert set(changed) == {"new", "c00", "arch", "c02", "c04b", "local-run"}
    assert {"c01", "c03"} <= gone and "c04" in changed["c04b"]["_lineage_ids"]
    listed = {r["id"]: r for r in get(client, path, order="recent", profile="default", limit=50)["sessions"]}
    assert all(row == listed[sid] for sid, row in changed.items())
    assert catch_up(client, path, after, profile="default")[:2] == ({}, set())


@pytest.mark.parametrize("path", [ONE, MANY])
def test_token_outlives_a_restart_but_not_a_restore(client, homes, path, tmp_path):
    home = homes["default"]
    fill(home, n=4)
    ask = {"profile": "default"}
    snapshot = tmp_path / "snap.db"
    assert open_store_admin(home / "state.db", read_only=True).backup_to(snapshot)
    with store(home) as s:
        chat(s, "later", 30)
    token = get(client, path, cursor_paging=1, order="recent", **ask)["changes_token"]
    close_stores_under(home)
    with store(home) as s:  # a new owner opens the store again
        s.runtime.begin_epoch(instance_id="restarted")
        s.sessions.set_title("c00", "after restart")
    changed, _, token = catch_up(client, path, token, **ask)
    assert set(changed) == {"c00"}
    close_stores_under(home)
    assert open_store_admin(home / "state.db", read_only=False).restore_from(snapshot)
    with store(home) as s:  # the same history again, so only the restore itself tells them apart
        chat(s, "later", 30)
        s.sessions.set_title("c00", "after restart")
    assert get(client, CHANGES[path], since=token, **ask)["reset"] is True


def test_replaced_file_and_ancient_token_reset(client, homes):
    home = homes["default"]
    fill(home, n=3)
    token = get(client, ONE, cursor_paging=1)["changes_token"]
    close_stores_under(home)
    db = sqlite3.connect(home / "state.db")
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    for suffix in ("-wal", "-shm"):
        (home / f"state.db{suffix}").unlink(missing_ok=True)
    shutil.copy(home / "state.db", home / "swap")
    os.replace(home / "swap", home / "state.db")
    assert get(client, CHANGES[ONE], since=token)["reset"] is True
    token = get(client, ONE, cursor_paging=1)["changes_token"]
    db = sqlite3.connect(home / "state.db")
    db.executemany("UPDATE sessions SET title = ? WHERE id = 'c00'", [(f"t{i}",) for i in range(2048)])
    db.commit()
    assert get(client, CHANGES[ONE], since=token)["reset"] is False
    db.execute("UPDATE sessions SET title = 'one more' WHERE id = 'c00'")
    db.commit()
    db.close()
    assert get(client, CHANGES[ONE], since=token)["reset"] is True


def test_later_pages_do_not_count_and_idle_changes_read_no_sessions(client, homes, monkeypatch):
    from persistence.sqlite._holder import StoreHolder
    fill(homes["default"])
    first = get(client, ONE, cursor_paging=1, limit=3)
    many = get(client, MANY, cursor_paging=1, limit=3)
    seen = []
    real = StoreHolder._read_retrying_ioerr

    def spy(self, fn):
        def traced(conn):
            conn.set_trace_callback(seen.append)
            try:
                return fn(conn)
            finally:
                conn.set_trace_callback(None)
        return real(self, traced)
    monkeypatch.setattr(StoreHolder, "_read_retrying_ioerr", spy)
    get(client, ONE, before_cursor=first["next_cursor"], limit=3)
    get(client, MANY, before_cursor=many["next_cursor"], limit=3)
    assert seen and not [q for q in seen if "COUNT(*)" in q and "sessions s" in q]
    assert not [q for q in seen if "OFFSET" in q]
    seen.clear()
    get(client, CHANGES[ONE], since=first["changes_token"])
    get(client, MANY, since=many["changes_token"])
    assert seen and not [q for q in seen if "FROM sessions " in q or "FROM sessions\n" in q]


@pytest.fixture
def failing(monkeypatch):
    from hermes_cli.web_routers import profiles as routes
    down, real = set(), routes._open_session_db_at_path

    def opener(db_path, **kw):
        if db_path.parent in down:
            raise sqlite3.OperationalError("disk I/O error")
        return real(db_path, **kw)
    monkeypatch.setattr(routes, "_open_session_db_at_path", opener)
    return down


def test_profiles_merge_and_a_failed_one_keeps_its_place(client, homes, failing):
    fill(homes["default"], "d", 9, 2)
    fill(homes["worker"], "w", 9, 2, 1)
    with store(homes["worker"]) as s:
        s.sessions.set_pinned("w00", True)
    old = get(client, MANY, limit=100)
    first, rows = walk(client, MANY, limit=4)
    assert sorted(ids(rows)) == sorted(ids(old["sessions"])) and first["profile_totals"] == old["profile_totals"]
    assert ids(rows[:4]) == ids(old["sessions"][:4]) and rows[4]["id"] == "w00"

    failing.add(homes["worker"])
    second = get(client, MANY, limit=4, before_cursor=first["next_cursor"])
    assert [e["profile"] for e in second["errors"]] == ["worker"] and second["total"] == 18
    failing.clear()
    rows, page = first["sessions"] + second["sessions"], second
    while page["next_cursor"]:
        page = get(client, MANY, limit=1 if len(rows) < 12 else 4, before_cursor=page["next_cursor"])
        rows += page["sessions"]
    assert sorted(ids(rows)) == sorted(ids(old["sessions"]))

    with store(homes["worker"]) as s:
        s.sessions.set_title("w05", "moved on")
    with store(homes["default"]) as s:
        s.sessions.delete("d03", media_root=str(homes["default"] / "media"))
    failing.add(homes["worker"])
    body = get(client, MANY, since=first["changes_token"])
    assert body["errors"][0]["profile"] == "worker" and body["deleted"] == [{"profile": "default", "id": "d03"}]
    failing.clear()
    body = get(client, MANY, since=body["next_token"])
    assert ids(body["sessions"]) == ["w05"] and body["sessions"][0]["profile"] == "worker"


def test_profile_down_on_the_first_page_arrives_later(client, homes, failing):
    fill(homes["default"], "d", 6)
    fill(homes["worker"], "w", 3, start=100)
    with store(homes["worker"]) as s:
        chat(s, "wpin", -50, pinned=True)
    failing.add(homes["worker"])
    first = page = get(client, MANY, limit=2, cursor_paging=1)
    failing.clear()
    rows = list(page["sessions"])
    while page["next_cursor"]:
        page = get(client, MANY, limit=2, before_cursor=page["next_cursor"])
        rows += page["sessions"]
    assert sorted(ids(rows)) == sorted(ids(get(client, MANY, limit=50)["sessions"]))
    assert get(client, MANY, since=first["changes_token"])["reset"] is True
    failing.update(homes.values())
    assert get(client, MANY, before_cursor=first["next_cursor"])["next_cursor"] is None


def test_profile_that_appears_while_paging_is_served_whole(client, homes):
    fill(homes["default"], "d", 6)
    first = get(client, MANY, limit=2, cursor_paging=1)
    fill(homes["worker"], "w", 3, start=100)
    with store(homes["worker"]) as s:
        chat(s, "wpin", -50, pinned=True)
    rows, page = list(first["sessions"]), first
    while page["next_cursor"]:
        page = get(client, MANY, limit=2, before_cursor=page["next_cursor"])
        rows += page["sessions"]
    assert sorted(ids(rows)) == sorted(ids(get(client, MANY, limit=50)["sessions"]))
    assert get(client, MANY, since=first["changes_token"])["reset"] is True


def test_narrowed_cursor(client, homes):
    fill(homes["default"], "d", 6, 2)
    fill(homes["worker"], "w", 6, 2, 1)
    first = get(client, MANY, limit=4, cursor_paging=1)
    page = get(client, MANY, limit=10, profile="worker", before_cursor=first["next_cursor"], narrow_cursor=1)
    assert ids(page["sessions"]) == ["w03", "w02", "w01", "w00"] and page["total"] == 6
    assert get(client, MANY, profile="worker", since=page["changes_token"])["reset"] is False


def test_narrowed_list_keeps_the_broader_token(client, homes):
    fill(homes["default"], "d", 6, 2)
    fill(homes["worker"], "w", 6, 2, 1)
    first = get(client, SIDE, recents_limit=4, cursor_paging=1)
    with store(homes["worker"]) as s:
        s.sessions.set_title("w05", "moved")
        chat(s, "w99", 99)
    page = get(client, MANY, limit=2, profile="worker", before_cursor=first["recents"]["next_cursor"],
               narrow_cursor=1, since=first["changes_token"])
    assert ids(page["sessions"]) == ["w03", "w02"] and page["total"] == 7
    body = get(client, MANY, profile="worker", since=page["changes_token"], with_totals=1)
    assert ids(body["sessions"]) == ["w99", "w05"] and body["profile_totals"] == {"worker": 7}
    assert "profile_totals" not in get(client, MANY, profile="worker", since=body["next_token"], with_totals=1)
    body = get(client, MANY, profile="worker", since=first["changes_token"], narrow_cursor=1, with_totals=1)
    assert ids(body["sessions"]) == ["w99", "w05"] and body["profile_totals"] == {"worker": 7}
    assert get(client, MANY, profile="worker", since=body["next_token"])["reset"] is False


def test_narrowed_cursor_with_a_row_filter(client, homes):
    fill(homes["default"], "d", 8)
    first = get(client, MANY, limit=3, cursor_paging=1)
    page = get(client, MANY, limit=2, search="hello", before_cursor=first["next_cursor"], narrow_cursor=1)
    assert ids(page["sessions"]) == ["d04", "d03"] and page["total"] == 8
    page = get(client, MANY, limit=5, search="hello", before_cursor=page["next_cursor"])
    assert ids(page["sessions"]) == ["d02", "d01", "d00"] and page["next_cursor"] is None


def test_sidebar_pages_and_changes(client, homes, failing):
    fill(homes["default"], "d", 8, 2)
    fill(homes["worker"], "w", 8, 2, 1)
    with store(homes["default"]) as s:
        for i in range(5):
            chat(s, f"m{i}", i, "telegram")
            chat(s, f"k{i}", i, "cron")
        s.sessions.set_pinned("d00", True)
    ask = {"recents_exclude": "cron,telegram", "messaging_sources": "telegram", "recents_limit": 5,
           "cron_limit": 2, "messaging_limit": 3}
    old, first = get(client, SIDE, **ask), get(client, SIDE, cursor_paging=1, **ask)
    for part in ("recents", "cron", "messaging"):
        assert {k: v for k, v in first[part].items() if k != "next_cursor"} == old[part]
    rows, cursor = list(first["recents"]["sessions"]), first["recents"]["next_cursor"]
    while cursor:
        page = get(client, SIDE, before_cursor=cursor, **ask)
        assert page["cron"]["sessions"] == []
        rows += page["recents"]["sessions"]
        cursor = page["recents"]["next_cursor"]
    assert sorted(ids(rows)) == sorted(ids(get(client, SIDE, **{**ask, "recents_limit": 100})["recents"]["sessions"]))
    assert client.get(SIDE, params={**ask, "recents_exclude": "x", "before_cursor": first["recents"]["next_cursor"]}
                      ).status_code == 400

    idle = get(client, SIDE, since=first["changes_token"], **ask)
    assert idle["reset"] is False and "profiles_usage" not in idle["recents"]
    with store(homes["default"]) as s:
        chat(s, "m9", 90, "telegram")
        s.sessions.set_archived("d05", True)
        s.sessions.set_title("k1", "job")
    body = get(client, SIDE, since=first["changes_token"], **ask)
    assert ids(body["messaging"]["sessions"]) == ["m9"] and ids(body["cron"]["sessions"]) == ["k1"]
    assert "d05" in body["recents"]["deleted_ids"] and body["recents"]["sessions"] == []
    assert body["recents"]["profiles_usage"]["default"]["sessions"] == 7
    assert body["messaging"]["profile_totals"] == {"default": 6}
    assert get(client, SIDE, since=first["changes_token"], **{**ask, "recents_profile": "worker"})["reset"] is True
    failing.add(homes["worker"])
    partial = get(client, SIDE, since=first["changes_token"], **ask)
    assert partial["errors"][0]["profile"] == "worker" and partial["reset"] is False


def test_cached_pages_keep_their_token_before_their_rows(client, homes, monkeypatch):
    from hermes_cli.web_routers import profiles as routes
    monkeypatch.setattr(routes, "_SIDEBAR_CACHE_TTL_SECONDS", 5.0)
    fill(homes["default"], n=6)
    one = get(client, SIDE, cursor_paging=1, recents_limit=3)
    assert get(client, SIDE, cursor_paging=1, recents_limit=3) == one
    scoped = get(client, SIDE, cursor_paging=1, recents_limit=3, recents_profile="default")["recents"]
    assert scoped["sessions"] == one["recents"]["sessions"]
    with store(homes["default"]) as s:
        s.sessions.set_title("c05", "fresh")
    assert ids(get(client, SIDE, since=one["changes_token"])["recents"]["sessions"]) == ["c05"]
    assert "next_cursor" not in get(client, SIDE, recents_limit=3)["recents"]


def test_sort_keys_place_every_row(client, homes):
    fill(homes["default"], n=5)
    with store(homes["default"]) as s:
        s.sessions.set_pinned("c00", True)
    for path in (ONE, MANY):
        page = get(client, path, cursor_paging=1, order="recent", limit=2, sort_keys=1)
        assert [k[2] for k in page["sort_keys"]] == ids(page["sessions"]) == ["c04", "c03", "c00"]
        assert "sort_keys" not in get(client, path, cursor_paging=1, order="recent", limit=2)
    side = get(client, SIDE, cursor_paging=1, recents_limit=2, sort_keys=1)
    assert [k[2] for k in side["recents"]["sort_keys"]] == ["c04", "c03", "c00"]
    after = get(client, SIDE, before_cursor=side["recents"]["next_cursor"], sort_keys=1)["recents"]
    assert [k[2] for k in after["sort_keys"]] == ["c02", "c01"]
    with store(homes["default"]) as s:
        chat(s, "new", 50)
    body = get(client, SIDE, since=side["changes_token"], sort_keys=1)["recents"]
    assert body["sort_keys"][0][2] == "new" and body["sort_keys"][0] > side["recents"]["sort_keys"][0]
    body = get(client, CHANGES[ONE], since=get(client, ONE, cursor_paging=1)["changes_token"], with_totals=1)
    assert "total" not in body
    token = get(client, ONE, cursor_paging=1)["changes_token"]
    with store(homes["default"]) as s:
        chat(s, "newer", 60)
    body = get(client, CHANGES[ONE], since=token, with_totals=1, sort_keys=1)
    assert body["total"] == 7 and body["sort_keys"][0][2] == "newer"


def test_changes_need_auth(client, homes):
    from hermes_cli.web_server import app
    assert TestClient(app).get(CHANGES[ONE], params={"since": "x"}).status_code == 401
