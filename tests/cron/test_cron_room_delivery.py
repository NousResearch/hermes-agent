"""Cron ``deliver: room:<id>`` posts into a real hosted room store under a temp HERMES_HOME."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from cron import scheduler_delivery as delivery
from gateway import hosted_rooms
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import hosted_owner_key

ROOM_ID = "room-cron"
MEMBERS = [{"member_id": f"m-{p}", "profile": p, "handle": p} for p in ("alpha", "beta")]


def _create(db):
    with _handle(db) as store:
        hosted_rooms.create_room(
            store, placement=_placement(db), room_id=ROOM_ID, name="Feed", members=MEMBERS,
            authority_gateway_id=hosted_rooms.local_authority_gateway_id())
    return db


def _posts(db) -> list[dict]:
    with _handle(db) as store:
        events = hosted_rooms.read_events(store, placement=_placement(db), room_id=ROOM_ID)["events"]
    return [e for e in events if e["kind"] == "message.user"]


def _handle(db):
    """A storage handle on the home holding the room store ``db``."""
    return open_persistence(profile_scope(home=db.parent))


def _placement(db) -> str:
    return "shared" if db.name == "shared-state.db" else "profile"


@pytest.fixture
def room_store():
    return _create(hosted_rooms.default_db_path())


def _job(**extra) -> dict:
    return {"id": "j1", "name": "Digest", "deliver": f"room:{ROOM_ID}", "execution_id": "exec-1", **extra}


def test_room_target_resolves_and_posts_job_output(room_store, monkeypatch):
    monkeypatch.setattr(delivery._sched, "load_config", lambda: {"cron": {"wrap_response": True}})

    assert delivery._resolve_delivery_targets(_job()) == [
        {"platform": "room", "chat_id": ROOM_ID, "thread_id": None}]
    assert delivery._deliver_result(_job(), "Three new issues today") is None
    assert delivery._deliver_result(_job(), "Three new issues today") is None  # same run: one post

    posts = _posts(room_store)
    assert len(posts) == 1
    assert posts[0]["payload"]["text"] == "Three new issues today"
    # No title mention: the post is written exactly as a gateway without display-name mentions reads it.
    assert set(posts[0]["payload"]) == {"text", "thread_id"}
    assert posts[0]["actor"] == {"kind": "user", "id": "cron:j1", "display_name": "Digest"}


def test_unknown_room_reports_a_delivery_error(room_store):
    error = delivery._deliver_result(_job(deliver="room:nope"), "x")

    assert error and "no live Group Chat" in error


def test_malformed_room_token_resolves_to_nothing():
    assert delivery._resolve_delivery_targets({"id": "j", "deliver": "room:"}) == []


def test_post_skips_the_unserved_session_store_copy_left_by_the_shared_store_import(room_store):
    leftover = _create(get_hermes_home() / "state.db")  # pre-isolation copy: no gateway owner entry

    assert delivery._deliver_result(_job(), "Digest ready") is None

    assert [p["payload"]["text"] for p in _posts(room_store)] == ["Digest ready"]
    assert _posts(leftover) == []


def test_post_goes_to_the_session_store_when_its_gateway_owns_the_room(room_store):
    owned = _create(get_hermes_home() / "state.db")
    with closing(sqlite3.connect(owned)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS state_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO state_meta(key, value) VALUES (?, 'owner')", (hosted_owner_key(ROOM_ID),))

    assert delivery._deliver_result(_job(), "Digest ready") is None

    assert [p["payload"]["text"] for p in _posts(owned)] == ["Digest ready"]
    assert _posts(room_store) == []


def test_named_profile_target_reaches_a_room_the_root_gateway_imported(room_store):
    """The root gateway imported the standalone room (shared copy fenced, its own state.db owns it);
    Room settings in the research view advertises room:<id>@research, which must post to that store."""
    from gateway.hosted_rooms_gateway_import import import_standalone_rooms
    root_store = hosted_rooms.default_db_path().with_name("state.db")
    with closing(sqlite3.connect(root_store)) as conn, conn:  # the root gateway's SessionDB owner table
        conn.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)")
    assert import_standalone_rooms(root_store) == 1
    research = get_hermes_home() / "profiles" / "research"
    research.mkdir(parents=True)
    (research / "config.yaml").write_text("{}\n", encoding="utf-8")

    assert delivery._deliver_result(_job(deliver=f"room:{ROOM_ID}@research"), "Digest ready") is None

    assert [p["payload"]["text"] for p in _posts(root_store)] == ["Digest ready"]
    assert _posts(room_store) == []


def test_room_a_profile_gateway_took_over_names_the_profile_remedy(room_store):
    from gateway.hosted_room_replicas import demote_room
    with _handle(room_store) as store:
        state = hosted_rooms.room_state(store, placement="shared", room_id=ROOM_ID)
        demote_room(store, placement="shared", room_id=ROOM_ID,
                    observed_gateway_id=state["authority_gateway_id"] + ":gateway-store",
                    observed_epoch=int(state["authority_epoch"]) + 1)

    error = delivery._deliver_result(_job(), "x")

    assert error and "managed by another gateway" in error and f"room:{ROOM_ID}@<that profile>" in error
    assert _posts(room_store) == []


def test_unknown_profile_target_says_so(room_store):
    error = delivery._deliver_result(_job(deliver=f"room:{ROOM_ID}@nosuch"), "x")

    assert error and "no profile named 'nosuch'" in error
    assert _posts(room_store) == []


@pytest.mark.parametrize("for_failure", [False, True])
def test_only_a_result_post_records_mentions_from_the_hosting_gateways_bot_titles(
    room_store, tmp_path, for_failure,
):
    import hermes_yaml as yaml

    owned = _create(get_hermes_home() / "state.db")
    with closing(sqlite3.connect(owned)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS state_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO state_meta(key, value) VALUES (?, 'owner')", (hosted_owner_key(ROOM_ID),))
    # beta is served from a home outside the install (``hosted_rooms.profiles``) and was renamed there;
    # the installed profiles/beta carries another title, which the room's gateway does not read.
    custom = (tmp_path / "beta-home").resolve()
    custom.mkdir()
    (custom / "profile.yaml").write_text(
        yaml.safe_dump({"ui_meta": {"hermes-bots": {"title": "Builder"}}}), encoding="utf-8")
    installed = get_hermes_home() / "profiles" / "beta"
    installed.mkdir(parents=True)
    (installed / "profile.yaml").write_text(
        yaml.safe_dump({"ui_meta": {"hermes-bots": {"title": "Stale"}}}), encoding="utf-8")
    (get_hermes_home() / "config.yaml").write_text(
        yaml.safe_dump({"hosted_rooms": {"profiles": {"beta": str(custom)}}}), encoding="utf-8")

    text = "@builder @alpha 오늘 보고서 확인" if for_failure else "@builder 오늘 보고서 확인"
    assert delivery._deliver_result(_job(), text, for_failure=for_failure) is None
    assert delivery._deliver_result(_job(), text, for_failure=for_failure) is None

    [post] = _posts(owned)
    assert post["payload"]["text"] == text
    if for_failure:
        from gateway.hosted_room_discussion import plan_next_task

        assert post["actor"]["id"] == "cron-notice:j1"
        assert set(post["payload"]) == {"text", "thread_id"}
        with _handle(owned) as store:
            room = hosted_rooms.room_state(store, placement="profile", room_id=ROOM_ID)
        decision = plan_next_task(room, [post], local_profiles=("alpha", "beta"))
        assert decision.status == "settled"
        assert decision.task is None
    else:
        assert post["payload"]["mentioned_member_ids"] == ["m-beta"]
        assert post["payload"]["mention_spans"] == [[0, 8, "m-beta"]]
