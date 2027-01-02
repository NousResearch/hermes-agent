"""Pages and changes, merged as a client merges them, equal a fresh read of the same list."""

import sqlite3

import pytest

from persistence.conversation.messages import NewMessage
from tests.fixtures.session_list_cursor import (
    BASE, CHANGES, MANY, ONE, SIDE, T, chat, compress, fill, follow, forge, get, ids, imported, keyed, make_client, make_failing, make_homes, opened, pairs, store, third, walk,
)


@pytest.fixture
def homes(monkeypatch, _isolate_hermes_home):
    return make_homes(monkeypatch)


@pytest.fixture
def client(homes):
    return make_client()


@pytest.fixture
def failing(monkeypatch):
    return make_failing(monkeypatch)


# ── order ──

@pytest.mark.parametrize("path", [ONE, MANY])
@pytest.mark.parametrize("order", ["created", "recent"])
def test_changes_keep_their_order_over_several_replies(client, homes, path, order):
    fill(homes["default"], n=4)
    token = get(client, path, cursor_paging=1, order=order)["changes_token"]
    for round_ in range(2):
        with store(homes["default"]) as s:
            for i in range(3):
                s.messages.append(f"c0{i}", NewMessage(role="user", content="x", timestamp=T + 100 - i + round_ * 50))
        fresh = get(client, path, cursor_paging=1, order=order, sort_keys=1)
        want = keyed(fresh)
        whole = get(client, CHANGES[path], since=token, sort_keys=1)
        assert ids(whole["sessions"]) == [i for i in ids(fresh["sessions"]) if i != "c03"]
        held = {}
        token = follow(client, path, token, held, limit=1)
        assert held == {at: v for at, v in want.items() if at[1] != "c03"}
    assert client.get(CHANGES[path], params={"since": forge({**opened(token), "o": "sideways"})}).status_code == 400


def test_narrowed_changes_take_the_order_asked_for(client, homes):
    fill(homes["default"], n=2)
    token = get(client, MANY, cursor_paging=1, order="recent")["changes_token"]
    with store(homes["default"]) as s:
        s.sessions.set_title("c00", "t")
    body = get(client, MANY, since=token, narrow_cursor=1, order="created", sort_keys=1, profile="default")
    assert body["sort_keys"][0][0] == body["sort_keys"][0][1]
    with store(homes["default"]) as s:
        s.sessions.set_title("c00", "u")
    body = get(client, MANY, since=body["next_token"], sort_keys=1, profile="default")
    assert body["sort_keys"][0][0] == body["sort_keys"][0][1]


# ── ties across profiles ──

@pytest.mark.parametrize("extra", [{}, {"order": "created"}, {"search": "hello"}])
def test_ties_across_three_profiles(client, homes, extra):
    every = third(homes)
    for home in every.values():
        imported(home, ("a", 0), ("b", 0), ("c", 10), ("é", 10))
    whole = pairs(get(client, MANY, cursor_paging=1, limit=50, **extra)["sessions"])
    assert len(whole) == 12 and whole[0] == ("zeta", "é")
    for limit in (1, 2, 4, 5):
        assert pairs(walk(client, MANY, limit=limit, **extra)[1]) == whole
    first = get(client, MANY, cursor_paging=1, limit=1, **extra)
    rest = get(client, MANY, limit=50, narrow_cursor=1, before_cursor=first["next_cursor"], **extra)
    assert pairs(rest["sessions"]) == whole[1:]
    rest = get(client, MANY, limit=50, narrow_cursor=1, profile="default", before_cursor=first["next_cursor"], **extra)
    assert pairs(rest["sessions"]) == [p for p in whole if p[0] == "default"]


def test_ties_on_the_sidebar(client, homes):
    for home in third(homes).values():
        imported(home, ("a", 0), ("b", 1))
    page = get(client, SIDE, cursor_paging=1, recents_limit=1)["recents"]
    rows = list(page["sessions"])
    while page["next_cursor"]:
        assert len(rows) < 20, "the walk does not end"
        page = get(client, SIDE, before_cursor=page["next_cursor"], recents_limit=1)["recents"]
        rows += page["sessions"]
    assert len(rows) == len(set(pairs(rows))) == 6


@pytest.mark.parametrize("holder", ["default", "worker", "zeta"])
@pytest.mark.parametrize("extra", [{}, {"search": "hello"}])
def test_ties_with_a_pin(client, homes, holder, extra):
    every = third(homes)
    for home in every.values():
        imported(home, ("a", 0), ("b", 10))
    with store(every[holder]) as s:
        s.sessions.set_pinned("b", True)
        s.sessions.set_pinned("a", True)
    for limit in (1, 2):
        got = pairs(walk(client, MANY, limit=limit, **extra)[1])
        assert len(got) == len(set(got)) == 6


def test_tie_outlives_a_failed_profile(client, homes, failing):
    every = third(homes)
    for home in every.values():
        imported(home, ("a", 0), ("b", 10))
    page = get(client, MANY, cursor_paging=1, limit=1)
    rows = list(page["sessions"])
    assert pairs(rows) == [("zeta", "b")]
    failing.add(every["worker"])
    page = get(client, MANY, limit=2, before_cursor=page["next_cursor"])
    rows += page["sessions"]
    assert pairs(page["sessions"]) == [("default", "b"), ("zeta", "a")]
    failing.clear()
    while page["next_cursor"]:
        assert len(rows) < 20, "the walk does not end"
        page = get(client, MANY, limit=1, before_cursor=page["next_cursor"])
        rows += page["sessions"]
    assert len(rows) == len(set(pairs(rows))) == 6


def test_tie_of_a_recovered_profile(client, homes, failing):
    every = third(homes)
    for home in every.values():
        imported(home, ("a", 0), ("b", 10))
    failing.update([every["default"], every["worker"]])
    page = get(client, MANY, cursor_paging=1, limit=1)
    rows = list(page["sessions"])
    failing.clear()
    while page["next_cursor"]:
        assert len(rows) < 20, "the walk does not end"
        page = get(client, MANY, limit=1, before_cursor=page["next_cursor"])
        rows += page["sessions"]
    assert len(rows) == len(set(pairs(rows))) == 6


def test_tie_keeps_a_place_already_further_on(client, homes, failing):
    every = third(homes)
    imported(every["default"], ("a", 0), ("b", 10), ("c", 20))
    imported(every["worker"], ("c", 20), ("d", 30), ("e", 40))
    imported(every["zeta"], ("z", 5))
    failing.add(every["worker"])
    page = get(client, MANY, cursor_paging=1, limit=1)
    rows = list(page["sessions"])
    assert pairs(rows) == [("default", "c")]
    failing.clear()
    while page["next_cursor"]:
        assert len(rows) < 20, "the walk does not end"
        page = get(client, MANY, limit=1, before_cursor=page["next_cursor"])
        rows += page["sessions"]
    assert len(rows) == len(set(pairs(rows))) == 7


def test_tie_on_the_longest_id(client, homes):
    for home in homes.values():
        imported(home, ("x" * 1024, 0))
    assert len(walk(client, MANY, limit=1)[1]) == 2


def test_malformed_tie_is_400(client, homes):
    for home in homes.values():
        imported(home, ("a", 0))
    good = opened(get(client, MANY, cursor_paging=1, limit=1)["next_cursor"])
    for bad in ({**good, "g": None, "p": {"default": [3, 1]}}, {**good, "p": {"default": [[*good["g"], 2], 1]}}):
        assert client.get(MANY, params={"before_cursor": forge(bad)}).status_code == 400


@pytest.mark.parametrize("extra", [{}, {"search": "hello"}])
def test_chat_restored_in_a_finished_profile_comes_later(client, homes, extra):
    imported(homes["default"], ("d1", 30), ("d2", 20), ("d3", 0))
    imported(homes["worker"], ("w1", 40), ("w2", 10))
    with store(homes["worker"]) as s:
        s.sessions.set_archived("w2", True)
    first = get(client, MANY, cursor_paging=1, limit=3, **extra)
    side = get(client, SIDE, cursor_paging=1, recents_limit=3)["recents"]
    assert pairs(first["sessions"]) == [("worker", "w1"), ("default", "d1"), ("default", "d2")]
    assert side["profiles_truncated"] == {"default": True, "worker": False}
    with store(homes["worker"]) as s:
        s.sessions.set_archived("w2", False)
    want = [("worker", "w2"), ("default", "d3")]
    rest = get(client, MANY, limit=5, before_cursor=first["next_cursor"], **extra)
    assert pairs(rest["sessions"]) == want and rest["next_cursor"] is None
    rest = get(client, MANY, limit=5, before_cursor=first["next_cursor"], narrow_cursor=1, profile="worker", **extra)
    assert pairs(rest["sessions"]) == want[:1]
    assert pairs(get(client, SIDE, before_cursor=side["next_cursor"])["recents"]["sessions"]) == want


# ── lineage of a chat that left the list ──

@pytest.mark.parametrize("extra", [{"search": "hello"}, {"active_before": BASE + 100}, {"max_messages": 1}])
def test_every_row_filter_removes_earlier_ids(client, homes, extra):
    imported(homes["default"], ("r", 0))
    with store(homes["default"]) as s:
        compress(s, "r", "mid", BASE + 20, "hello again")
    first = get(client, MANY, cursor_paging=1, **extra)
    assert ids(first["sessions"]) == ["mid"]
    with store(homes["default"]) as s:
        compress(s, "mid", "tip", BASE + 500, n=2)
    body = get(client, MANY, since=first["changes_token"], **extra)
    assert body["sessions"] == [] and sorted(body["deleted_ids"]) == ["mid", "r", "tip"]
    assert sorted(d["id"] for d in body["deleted"]) == ["mid", "r", "tip"]


def test_store_filters_remove_earlier_ids(client, homes):
    with store(homes["default"]) as s:
        chat(s, "r", 1, "telegram")
    ask = {"recents_exclude": "telegram", "messaging_sources": "telegram"}
    tokens = {p: get(client, p, cursor_paging=1)["changes_token"] for p in (ONE, MANY)}
    side = get(client, SIDE, cursor_paging=1, **ask)["changes_token"]
    with store(homes["default"]) as s:
        compress(s, "r", "tip", T + 50, source="telegram")
    body = get(client, SIDE, since=side, **ask)
    assert ids(body["messaging"]["sessions"]) == ["tip"] and {"r", "tip"} <= set(body["recents"]["deleted_ids"])
    with store(homes["default"]) as s:
        s.sessions.set_archived("tip", True)
    for path, token in tokens.items():
        assert {"r", "tip"} <= set(get(client, CHANGES[path], since=token)["deleted_ids"])
    assert {"r", "tip"} <= set(get(client, SIDE, since=body["next_token"], **ask)["messaging"]["deleted_ids"])


# ── totals ──

def test_sidebar_total_survives_idle_failed_and_split_reads(client, homes, failing, monkeypatch):
    from hermes_cli.web_routers import session_pages
    every = third(homes)
    (homes["default"] / "profiles" / "empty").mkdir()
    for name, home in every.items():
        with store(home) as s:
            chat(s, f"{name}1", 1, "telegram")
            chat(s, f"{name}2", 2, "telegram")
    ask = {"messaging_sources": "telegram"}
    first = get(client, SIDE, cursor_paging=1, **ask)
    assert first["messaging"]["total"] == 6
    real = session_pages._fresh_totals
    monkeypatch.setattr(session_pages, "_fresh_totals", lambda *a: pytest.fail("counted on an idle read"))
    idle = get(client, SIDE, since=first["changes_token"], **ask)
    assert idle["next_token"] == first["changes_token"] and "total" not in idle["messaging"]
    monkeypatch.setattr(session_pages, "_fresh_totals", real)

    for name, home in every.items():
        with store(home) as s:
            chat(s, f"{name}3", 3, "telegram")
    failing.add(every["worker"])
    body = get(client, SIDE, since=idle["next_token"], **ask)
    assert body["messaging"]["total"] == 8 and body["errors"][0]["profile"] == "worker"
    failing.clear()
    body = get(client, SIDE, since=body["next_token"], **ask)
    assert body["messaging"]["total"] == 9
    for name, home in every.items():
        with store(home) as s:
            chat(s, f"{name}4", 4, "telegram")
    token, more = body["next_token"], True
    while more:
        body = get(client, SIDE, since=token, changes_limit=1, **ask)
        token, more = body["next_token"], body["has_more"]
        assert 9 < body["messaging"]["total"] <= 12
    assert body["messaging"]["total"] == get(client, SIDE, **ask)["messaging"]["total"] == 12

    bare = opened(token)
    bare["p"] = {n: v[:4] if isinstance(v, list) else v for n, v in bare["p"].items()}
    assert get(client, SIDE, since=forge(bare), **ask)["reset"] is True


def test_narrowed_totals_cover_profiles_put_off(client, homes):
    for name, home in homes.items():
        fill(home, name, 3)
    token = get(client, SIDE, cursor_paging=1)["changes_token"]
    for name, home in homes.items():
        with store(home) as s:
            s.sessions.set_title(f"{name}00", "t")
            s.sessions.set_title(f"{name}01", "u")
    body = get(client, MANY, since=token, narrow_cursor=1, with_totals=1, limit=1)
    assert body["has_more"] and body["profile_totals"] == {"default": 3, "worker": 3}


def test_narrowed_totals_include_quiet_profiles_at_limit(client, homes):
    for name, home in homes.items():
        with store(home) as s:
            chat(s, name, 1, "telegram")
            chat(s, f"{name}-other", 2)
    token = get(client, MANY, cursor_paging=1)["changes_token"]
    with store(homes["default"]) as s:
        s.sessions.set_title("default", "edit")
    body = get(client, MANY, since=token, source="telegram", narrow_cursor=1, with_totals=1, limit=1)
    assert not body["has_more"] and ids(body["sessions"]) == ["default"]
    assert body["profile_totals"] == {"default": 1, "worker": 1}


@pytest.mark.parametrize("gone", [False, True])
def test_narrowed_profile_set(client, homes, gone):
    fill(homes["default"], n=2)
    worker = homes["worker"]
    if gone:
        fill(worker, "w", 1)
    first = get(client, MANY, cursor_paging=1, limit=1)
    if gone:
        worker.rename(worker.parent / ".away")
    with store(homes["default"]) as s:
        s.sessions.set_title("c00", "updated")
    body = get(client, MANY, since=first["changes_token"], narrow_cursor=1, source="cli", with_totals=1)
    assert body["reset"] is gone
    if not gone:
        assert ids(body["sessions"]) == ["c00"] and body["profile_totals"] == {"default": 2}


@pytest.mark.parametrize("carry_page", [False, True])
def test_narrowed_visibility_change(client, homes, carry_page):
    home = homes["worker"]
    with store(home) as s:
        chat(s, "p", 1)
        chat(s, "q", 2)
        chat(s, "child", 3, "subagent", parent_session_id="p", model_config={"_delegate_from": "p"})
    first = get(client, MANY, cursor_paging=1, limit=1, order="recent")
    (home / "config.yaml").write_text("sessions:\n  show_subagents: true\n", encoding="utf-8")
    ask = dict(since=first["changes_token"], narrow_cursor=1, profile="worker", order="recent")
    if carry_page:
        page = get(client, MANY, before_cursor=first["next_cursor"], **ask)
        ask = dict(since=page["changes_token"], profile="worker")
    assert get(client, MANY, **ask)["reset"] is True


@pytest.mark.parametrize("edit_again", [False, True])
def test_narrowed_total_retries_a_quiet_profile(client, homes, failing, edit_again):
    for name, home in homes.items():
        with store(home) as s:
            chat(s, name, 1, "telegram")
            chat(s, f"{name}-other", 2)
    token = get(client, MANY, cursor_paging=1)["changes_token"]
    with store(homes["default"]) as s:
        s.sessions.set_title("default", "edit")
    ask = {"source": "telegram", "with_totals": 1, "limit": 1}
    failing.add(homes["worker"])
    partial = get(client, MANY, since=token, narrow_cursor=1, **ask)
    assert partial["errors"][0]["profile"] == "worker" and partial["profile_totals"] == {"default": 1}
    failing.clear()
    if edit_again:
        with store(homes["default"]) as s:
            s.sessions.set_title("default", "again")
    retry = get(client, MANY, since=partial["next_token"], **ask)
    assert not retry["reset"] and not retry["errors"] and not retry["has_more"]
    counts = {**partial["profile_totals"], **retry.get("profile_totals", {})}
    assert counts == get(client, MANY, cursor_paging=1, source="telegram")["profile_totals"]
    assert "profile_totals" not in get(client, MANY, since=retry["next_token"], **ask)


def test_sidebar_archived_pin_does_not_change_total_on_rename(client, homes):
    with store(homes["default"]) as s:
        chat(s, "pin", 1, "telegram", pinned=True, archived=True)
    with store(homes["worker"]) as s:
        chat(s, "live", 2, "telegram")
    ask = {"messaging_sources": "telegram"}
    first = get(client, SIDE, cursor_paging=1, **ask)
    with store(homes["default"]) as s:
        s.sessions.set_title("pin", "renamed")
    delta = get(client, SIDE, since=first["changes_token"], **ask)["messaging"]
    fresh = get(client, SIDE, cursor_paging=1, **ask)["messaging"]
    assert sorted(ids(fresh["sessions"])) == ["live", "pin"]
    assert ids(delta["sessions"]) == ["pin"]
    assert first["messaging"]["total"] == delta["total"] == fresh["total"] == 1


# ── journal ──

def test_claim_with_a_null_revision(homes):
    with store(homes["default"]) as s:
        chat(s, "local-run", 1, "oneshot")
        epoch = s.runtime.begin_epoch(instance_id="e")
        s.admissions.admit(epoch=epoch, principal_id="p", session_id="local-run", request_id="r", payload={"text": "r"})
        db = sqlite3.connect(homes["default"] / "state.db")
        db.execute("UPDATE state_meta SET value = NULL WHERE key = 'sessions_list_revision'")
        db.commit()
        assert s.admissions.claim(epoch=epoch, session_id="local-run")
        assert db.execute("SELECT CAST(value AS INTEGER) FROM state_meta WHERE key = 'sessions_list_revision'"
                          ).fetchone() == (1,)
        assert db.execute("SELECT revision, session_id FROM sessions_change_journal").fetchall() == [(1, "local-run")]
        db.close()
