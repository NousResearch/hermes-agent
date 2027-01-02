"""Walks and changes over profiles that appear, fail, vanish and return, and over chats deleted mid-read."""

import random
import sqlite3
from contextlib import closing

import pytest

from hermes_cli import profiles
from hermes_cli.web_routers import profiles as routes
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from tests.fixtures.session_list_cursor import (
    BASE, CHANGES, MANY, ONE, SIDE, follow, get, ids, imported, keyed, make_client, make_failing, make_homes, merge, pairs, store, totals, walk,
)

NAMES = ("default", "worker", "zeta", "omega")


@pytest.fixture
def homes(monkeypatch, _isolate_hermes_home):
    return make_homes(monkeypatch)


@pytest.fixture
def client(homes):
    return make_client()


class Places:
    """Four profiles, each readable, failing, without a store, or not there at all."""

    def __init__(self, monkeypatch, homes, rng):
        self.rng, self.down = rng, make_failing(monkeypatch)
        self.homes = {n: homes.get(n) or homes["default"] / "profiles" / n for n in NAMES}
        self.state, self.rows = {}, {}
        for n, home in self.homes.items():
            home.mkdir(parents=True, exist_ok=True)
            (home / "config.yaml").write_text("{}\n", encoding="utf-8")
            at = {f"{'shared' if i < 2 else n}{i}": rng.choice([0, 10, 10, 20, 30, 40, 50]) for i in range(rng.choice([1, 4, 7]))}
            imported(home, *at.items())
            with store(home) as s:
                self.rows[n] = {sid: i % 4 == 3 for i, sid in enumerate(at)}
                for i, sid in enumerate(at):
                    s.sessions.set_pinned(sid, self.rows[n][sid])
                    if i % 2:
                        s.sessions.set_title(sid, f"plan {i}")
            self.state[n] = "ok"

    def put(self, name, state):
        home, old = self.homes[name], self.state[name]
        aside = home.parent / f".{name}-away"
        if old == "gone":
            aside.rename(home)
        elif old == "storeless":
            (home / "state.db.away").rename(home / "state.db")
        self.down.discard(home)
        if state == "gone":
            home.rename(aside)
        elif state == "storeless":
            (home / "state.db").rename(home / "state.db.away")
        elif state == "failing":
            self.down.add(home)
        self.state[name] = state
        routes._sidebar_profile_cache_clear()

    def shuffle(self, often):
        for name in NAMES:
            if self.rng.random() < often:
                states = ["ok", "ok", "failing", "storeless", "gone"]
                self.put(name, self.rng.choice(states[:4] if name == "default" else states))

    def readable(self, title=None):
        found = set()
        for name in NAMES:
            if self.state[name] == "ok":
                with store(self.homes[name]) as s:
                    found |= {(name, sid) for sid in self.rows[name] if title is None or title in (s.sessions.get_title(sid) or "")}
        return found


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("path", [MANY, SIDE])
def test_a_walk_serves_every_readable_chat_once(client, homes, monkeypatch, path, seed):
    rng = random.Random(seed)
    world = Places(monkeypatch, homes, rng)
    world.shuffle(0.5)
    limit = rng.choice([1, 2, 3])
    ask = {"order": "recent", "limit": limit} if path == MANY else {"recents_limit": limit}
    narrow_at = rng.choice([None, 1, 2, 3]) if path == MANY else None

    def rows(body):
        return pairs((body if path == MANY else body["recents"])["sessions"])

    def following(body):
        return (body if path == MANY else body["recents"])["next_cursor"]

    body = get(client, path, cursor_paging=1, **ask)
    served, title, pages = rows(body), None, 1
    while (cursor := following(body)) is not None:
        pages += 1
        assert pages < 120, "the walk does not end"
        world.shuffle(0.3)
        extra = {}
        if pages == narrow_at:
            title, ask, extra = "plan", {**ask, "search": "plan"}, {"narrow_cursor": 1}
        body = get(client, path, before_cursor=cursor, **ask, **extra)
        served += rows(body)
    assert len(served) == len(set(served)), "a chat came twice"
    assert world.readable(title) <= set(served)


@pytest.mark.parametrize("gone", ["storeless", "gone"])
@pytest.mark.parametrize("path", [MANY, SIDE])
def test_an_absent_store_keeps_its_place_but_no_cursor_alone(client, homes, monkeypatch, path, gone):
    world = Places(monkeypatch, homes, random.Random(5))
    ask, part = ({"order": "recent", "limit": 2}, None) if path == MANY else ({"recents_limit": 2}, "recents")

    def slice_(**kw):
        body = get(client, path, **ask, **kw)
        return body[part] if part else body

    first = slice_(cursor_paging=1)
    for name in NAMES[1:]:
        world.put(name, gone)
    held, rows, pages = first["next_cursor"], pairs(first["sessions"]), 0
    while held is not None:
        pages += 1
        assert pages < 12, "profiles that are not there keep the walk alive"
        last, page = held, slice_(before_cursor=held)
        rows, held = rows + pairs(page["sessions"]), page["next_cursor"]
    for name in NAMES[1:]:
        world.put(name, "ok")
    while last is not None:  # the last cursor still knows every place
        page = slice_(before_cursor=last)
        rows, last = rows + pairs(page["sessions"]), page["next_cursor"]
    assert sorted(rows) == sorted(world.readable())


LISTS = {"all": {}, "plan": {"search": "plan"}, "cli": {"source": "cli"}, "worker": {"profile": "worker"}}


@pytest.mark.parametrize("seed", range(24))
def test_changes_over_flapping_profiles_match_a_fresh_read(client, homes, monkeypatch, seed):
    """Each list is narrowed from one shared token, as a client with several open lists reads. Meanwhile profiles fail,
    lose their store or are removed, and ``show_subagents`` changes."""
    rng = random.Random(seed)
    world = Places(monkeypatch, homes, rng)
    fresh = {"cursor_paging": 1, "order": "recent", "limit": 100, "sort_keys": 1}
    shown = dict.fromkeys(NAMES, False)
    for name in NAMES:
        with store(world.homes[name]) as s:
            s.sessions.create(NewSession(session_id="run", source="subagent", parent_session_id=next(iter(world.rows[name])),
                                         model_config={"_delegate_from": next(iter(world.rows[name]))}))
            s.messages.append("run", NewMessage(role="user", content="plan", timestamp=BASE + 60))
        if rng.random() < 0.2:
            world.put(name, rng.choice(["storeless", "ok"]))

    def flip(name):
        shown[name] = not shown[name]
        home = world.homes[name]
        home = home.parent / f".{name}-away" if world.state[name] == "gone" else home
        (home / "config.yaml").write_text(f"sessions:\n  show_subagents: {str(shown[name]).lower()}\n", encoding="utf-8")

    first = get(client, MANY, cursor_paging=1, order="recent", limit=2)
    lists = {title: [keyed(get(client, MANY, **fresh, **ask)), first["changes_token"], {}] for title, ask in LISTS.items()}

    def narrow(title, ask, limit):
        """The first read of a narrowed list: its changes at once, or a page that carries the token on."""
        _, token, counts = lists[title]
        if first["next_cursor"] and rng.random() < 0.5:
            page = get(client, MANY, before_cursor=first["next_cursor"], since=token, narrow_cursor=1, order="recent",
                       limit=limit, sort_keys=1, **ask)
            counts.update(totals(page))
            token = page["changes_token"]
            return get(client, MANY, since=token, with_totals=1, sort_keys=1, limit=limit, **ask)
        return get(client, MANY, since=token, narrow_cursor=1, order="recent", with_totals=1, sort_keys=1, limit=limit, **ask)

    last = rng.choice([0, 1, 3])
    for turn in range(last + 1):
        for name in NAMES:
            states = ["ok", "ok", "ok", "failing", "storeless", "gone"]
            if name in ("default", "worker"):  # one is always there, the other is asked for by name
                states.remove("gone")
            if turn == last:
                states.remove("failing")
            if rng.random() < 0.3 or (turn == last and world.state[name] == "failing"):
                world.put(name, rng.choice(states))
            if rng.random() < 0.15:
                flip(name)
            if rng.random() < 0.4 and world.state[name] in ("ok", "failing"):
                with store(world.homes[name]) as s:
                    s.sessions.set_title(rng.choice(sorted(world.rows[name])), f"{rng.choice(['plan', 'other'])} t{turn}")
        for title, ask in LISTS.items():
            held, token, counts = lists[title]
            limit = rng.choice([1, 2, 50])
            while True:
                body = (narrow(title, ask, limit) if turn == 0 and token == first["changes_token"] else
                        get(client, MANY, since=token, with_totals=1, sort_keys=1, limit=limit, **ask))
                if body["reset"]:
                    body = get(client, MANY, **fresh, **ask)
                    held, token, counts = keyed(body), body["changes_token"], totals(body)
                    break
                merge(held, body)
                counts.update(body.get("profile_totals", {}))
                token = body["next_token"]
                if not body["has_more"]:
                    break
            lists[title] = [held, token, counts]
    for title, ask in LISTS.items():
        now = get(client, MANY, **fresh, **ask)
        held, _, counts = lists[title]
        assert held == keyed(now), title
        assert {n: c for n, c in counts.items() if c} == {n: c for n, c in totals(now).items() if c}, title


# ── one store ──

@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("path", [ONE, MANY])
def test_chats_deleted_while_a_page_is_read(client, homes, monkeypatch, path, seed):
    from persistence.sqlite.conversation._store import session_pages

    rng = random.Random(seed)
    rows = {f"c{n:02}": n // 2 for n in range(20)}
    imported(homes["default"], *rows.items())
    live, hydrate = set(rows), session_pages._hydrate

    def racing(holder, scope, keys, compact):
        """Another process deletes some, or all, of the page between its ranking and its rows."""
        found = [k[2] for k in keys if k[2] in live]
        if found and rng.random() < 0.5:
            gone = found if rng.random() < 0.5 else rng.sample(found, 1)
            live.difference_update(gone)
            with closing(sqlite3.connect(holder.db_path)) as conn:
                marks = ",".join("?" * len(gone))
                conn.execute(f"DELETE FROM messages WHERE session_id IN ({marks})", gone)
                conn.execute(f"DELETE FROM sessions WHERE id IN ({marks})", gone)
                conn.commit()
        return hydrate(holder, scope, keys, compact)

    monkeypatch.setattr(session_pages, "_hydrate", racing)
    _, served = walk_ids(client, path, limit=rng.choice([2, 3]))
    assert len(served) == len(set(served))
    assert live <= set(served)


def walk_ids(client, path, limit):
    body = get(client, path, cursor_paging=1, order="recent", limit=limit)
    served = ids(body["sessions"])
    while body["next_cursor"]:
        body = get(client, path, before_cursor=body["next_cursor"], order="recent", limit=limit)
        served += ids(body["sessions"])
    return body, served


@pytest.mark.parametrize("path", [ONE, MANY])
def test_an_upgraded_store_gives_a_token_before_its_next_write(client, homes, path):
    """An older version counted revisions and named no row."""
    for home in homes.values():
        imported(home, ("c0", 0), ("c1", 10))
        with closing(sqlite3.connect(home / "state.db")) as conn:
            conn.execute("DELETE FROM sessions_change_journal")
            conn.commit()
    body = get(client, path, cursor_paging=1, order="recent", sort_keys=1)
    assert body["changes_token"]
    held = keyed(body)
    for n in range(3):
        with store(homes["default"]) as s:
            s.sessions.set_title("c0", f"t{n}")
        follow(client, path, body["changes_token"], held, limit=1)
        assert held == keyed(get(client, path, cursor_paging=1, order="recent", sort_keys=1))
    with closing(sqlite3.connect(homes["default"] / "state.db")) as conn:  # the older version writes once more
        conn.execute("DELETE FROM sessions_change_journal WHERE revision = (SELECT MAX(revision) FROM sessions_change_journal)")
        conn.commit()
    assert get(client, CHANGES[path], since=body["changes_token"])["reset"] is True


@pytest.mark.parametrize("path", [ONE, MANY])
@pytest.mark.parametrize("length", [1024, 1025, 4000])
def test_a_cursor_takes_an_id_of_any_length(client, homes, path, length):
    long = ["x" * length + str(n) for n in range(3)]
    imported(homes["default"], *((sid, 0) for sid in long))
    imported(homes["worker"], ("w", 0))
    _, served = walk(client, path, limit=1)
    assert [s for s in ids(served) if s != "w"] == long[::-1]


def test_changed_subagent_visibility_resets_the_changes(client, homes):
    imported(homes["default"], ("c0", 0))
    with store(homes["default"]) as s:
        s.messages.append("c0", NewMessage(role="user", content="x", timestamp=BASE + 9))
    token = get(client, MANY, cursor_paging=1, order="recent", profile="default")["changes_token"]
    (homes["default"] / "config.yaml").write_text("sessions:\n  show_subagents: true\n", encoding="utf-8")
    assert get(client, MANY, since=token, profile="default")["reset"] is True
