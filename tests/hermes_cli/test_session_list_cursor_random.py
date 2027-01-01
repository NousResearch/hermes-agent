"""Random walks and changes over two profiles that share ids, merged as a client merges them, equal a fresh read."""

import random

import pytest

from persistence.conversation.messages import NewMessage
from tests.fixtures.session_list_cursor import (
    BASE, MANY, ONE, SIDE, compress, follow, get, imported, keyed, make_client, make_homes, merge, pairs, store, totals, walk,
)


@pytest.fixture
def homes(monkeypatch, _isolate_hermes_home):
    return make_homes(monkeypatch)


@pytest.fixture
def client(homes):
    return make_client()


FILTERS = [{}, {"archived": "only"}, {"archived": "include"}, {"source": "telegram"}, {"exclude_sources": "telegram"},
           {"min_messages": 2}]
ROW_FILTERS = [{"search": "hello"}, {"search": "plan"}, {"max_messages": 2}, {"active_before": BASE + 400}]


class World:
    def __init__(self, homes, rng):
        self.homes, self.rng, self.clock, self.n = homes, rng, 300, 0
        self.live = {name: {} for name in homes}
        for name, home in homes.items():
            rows = [(f"c{i}", (i // 2) * 10) for i in range(8) if i < 6 or name == "default"]
            imported(home, *rows[:5])
            imported(home, *rows[5:], source="telegram")
            self.live[name] = {sid: (sid, "cli" if (sid, at) in rows[:5] else "telegram") for sid, at in rows}

    def step(self):
        rng = self.rng
        name = rng.choice(sorted(self.homes))
        live = self.live[name]
        self.clock += rng.choice([0, 0, 7, 60])
        self.n += 1
        at = BASE + self.clock
        op = rng.choice(["new", "say", "say", "title", "archive", "pin", "compress", "compress", "delete"])
        if op == "new" or not live:
            sid, source = f"n{self.n // 2}", rng.choice(["cli", "telegram"])
            if sid in live or sid in self.used(name):
                return
            imported(self.homes[name], (sid, self.clock), source=source)
            live[sid] = (sid, source)
            return
        root = rng.choice(sorted(live))
        tip, source = live[root]
        with store(self.homes[name]) as s:
            getattr(self, f"_{op}")(s, name, root, tip, source, at)

    def _say(self, s, name, root, tip, source, at):
        s.messages.append(tip, NewMessage(role="user", content="more", timestamp=at))

    def _title(self, s, name, root, tip, source, at):
        s.sessions.set_title(tip, f"plan {self.n}")

    def _archive(self, s, name, root, tip, source, at):
        s.sessions.set_archived(tip, self.rng.random() < 0.6)

    def _pin(self, s, name, root, tip, source, at):
        s.sessions.set_pinned(tip, self.rng.random() < 0.5)

    def _compress(self, s, name, root, tip, source, at):
        compress(s, tip, f"{root}x{self.n}", at, self.rng.choice(["summary", "hello"]), self.rng.choice([1, 3]), source)
        self.live[name][root] = (f"{root}x{self.n}", source)

    def _delete(self, s, name, root, tip, source, at):
        s.sessions.delete(self.live[name].pop(root)[0], include_compression_chain=True,
                          media_root=str(self.homes[name] / "media"))
        self.used(name).add(root)

    def used(self, name):
        return self.__dict__.setdefault("gone", {}).setdefault(name, set())


def fresh(client, path, ask):
    return get(client, path, cursor_paging=1, limit=100, sort_keys=1, **ask)


@pytest.mark.parametrize("seed,path,order", [(1, ONE, "created"), (2, ONE, "recent"), (3, MANY, "created"),
                                             (4, MANY, "recent")])
def test_random_walks_and_changes_match_a_fresh_read(client, homes, seed, path, order):
    rng = random.Random(seed)
    world = World(homes if path == MANY else {"default": homes["default"]}, rng)
    chosen = [{}, *rng.sample(FILTERS[1:], 1 if path == MANY else 2), *(rng.sample(ROW_FILTERS, 2) if path == MANY else [])]
    asks = [{"order": order, **f} for f in chosen]
    state = []
    for ask in asks:
        body = fresh(client, path, ask)
        state.append([ask, keyed(body), body["changes_token"], totals(body)])
    for _ in range(5):
        ask = rng.choice(asks)
        want = pairs(fresh(client, path, ask)["sessions"])
        got = pairs(walk(client, path, limit=rng.choice([2, 3]), **ask)[1])
        assert sorted(got) == sorted(want), ask
        for _ in range(4):
            world.step()
        if path == MANY:
            ask = rng.choice(asks)
            body = get(client, MANY, since=state[0][2], narrow_cursor=1, with_totals=1, limit=rng.choice([1, 2]), **ask)
            assert body["profile_totals"] == totals(fresh(client, path, ask)), ask
        for entry in state:
            ask, held, token, counts = entry
            rest = {k: v for k, v in ask.items() if k != "order"}
            entry[2] = follow(client, path, token, held, counts, limit=rng.choice([1, 3, 50]), **rest)
            now = fresh(client, path, ask)
            assert held == keyed(now) and counts == totals(now), ask


@pytest.mark.parametrize("seed", [6, 7])
def test_random_sidebar_changes_match_a_fresh_read(client, homes, seed):
    rng = random.Random(seed)
    world = World(homes, rng)
    ask = {"recents_exclude": "telegram", "messaging_sources": "telegram", "sort_keys": 1}
    big = {"recents_limit": 200, "messaging_limit": 200}
    for home in homes.values():
        with store(home) as s:
            s.sessions.set_pinned("c5", True)
            s.sessions.set_archived("c5", True)
    first = get(client, SIDE, cursor_paging=1, **ask, **big)
    held = {part: keyed(first[part]) for part in ("recents", "messaging")}
    token, total = first["changes_token"], first["messaging"]["total"]
    counts, usage = dict(first["messaging"]["profile_totals"]), dict(first["recents"]["profiles_usage"])
    for _ in range(5):
        for _ in range(5):
            world.step()
        while True:
            body = get(client, SIDE, since=token, changes_limit=rng.choice([1, 4, 100]), **ask)
            for part, rows in held.items():
                merge(rows, body[part])
            token, total = body["next_token"], body["messaging"].get("total", total)
            counts.update(body["messaging"].get("profile_totals", {}))
            usage.update(body["recents"].get("profiles_usage", {}))
            if not body["has_more"]:
                break
        now = get(client, SIDE, cursor_paging=1, **ask, **big)
        assert held == {part: keyed(now[part]) for part in held}
        assert total == now["messaging"]["total"] == get(client, SIDE, cursor_paging=1, messaging_limit=1, **ask)["messaging"]["total"]
        assert counts == now["messaging"]["profile_totals"] and usage == now["recents"]["profiles_usage"]
