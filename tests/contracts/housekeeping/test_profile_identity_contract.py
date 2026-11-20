"""Contract suite for the profile_identity capability.

Every case runs a real assembled backend, seeds a profile's identity through the public sessions, routing, bindings and maintenance operations, and observes through public reads. The behaviour pinned for ``rekey_profile`` / ``purge_profile``: names stripped, empty or equal names a no-op with empty counts, collisions refused before any write, one count per facet the store has, the API binding and local creation receipts moved with the name, a reply in the delivery ledger moved by a rename and abandoned by a purge unless it was delivered.
"""

from __future__ import annotations

import dataclasses
import json
import time

import pytest

from persistence import Conflict, ProfileScope, SessionId
from persistence.authority.bindings import NewApiBinding, NewSessionBinding
from persistence.authority.coordination import OwnerStamp, RecordedOwner
from persistence.conversation.sessions import NewSession
from persistence.housekeeping.profile_identity import ProfileIdentityCollision, ProfilePurgeCounts, ProfileRekeyCounts, profile_namespace
from tests.contracts.authority.test_bindings_api_contract import STAMP, STARTED
from tests.contracts.authority.test_bindings_contract import begin

NS = "telegram"
NS_ALT = "discord"

OLD, NEW, BYSTANDER = "alpha", "beta", "alpha_x"


def _entry(key: str, session_id: str, profile: str | None = None) -> str:
    return json.dumps({"session_key": key, "session_id": session_id, "origin": {"profile": profile, "platform": NS} if profile else None})


def seed_profile(backend, scope: ProfileScope, profile: str, tag: str) -> None:
    """One session (owner tag and origin naming the profile), one routing entry in NS, one in NS_ALT, one topic binding, all keyed under the profile's namespace."""
    store = backend.open(scope)
    key = profile_namespace(profile) + f"{NS}:{tag}"
    sid = f"{profile}-{tag}"
    store.sessions.create(NewSession(session_id=SessionId(sid), source=NS, session_key=key, profile_name=profile, origin={"profile": profile}))
    store.routing.upsert_routing_entry(key, _entry(key, sid, profile), routing_scope=NS)
    alt = profile_namespace(profile) + f"{NS_ALT}:{tag}"
    store.routing.upsert_routing_entry(alt, _entry(alt, sid), routing_scope=NS_ALT)
    store.routing.bind_topic(chat_id=f"chat-{profile}", thread_id=f"thread-{tag}", user_id="u1", session_key=key, session_id=sid, profile_name=profile)


def keys_of(backend, scope: ProfileScope, profile: str, tag: str, *, owner: str | None = None) -> dict:
    """Every place the identity shows: the session's key, owner and origin, the two routing scopes' keys and payloads, the binding under ``owner``."""
    store = backend.open(scope)
    session = store.sessions.get(SessionId(f"{profile}-{tag}"))
    main = store.routing.load_routing_entries(routing_scope=NS)
    binding = store.routing.get_topic_binding(chat_id=f"chat-{profile}", thread_id=f"thread-{tag}", profile_name=owner or profile)
    return {
        "session": (session.session_key, session.profile_name, dict(session.origin or {})) if session else None,
        "main_keys": sorted(main),
        "alt_keys": sorted(store.routing.load_routing_entries(routing_scope=NS_ALT)),
        "payloads": sorted((json.loads(text)["session_key"], (json.loads(text)["origin"] or {}).get("profile") or "") for text in main.values()),
        "binding_key": binding.session_key if binding else None,
    }


def test_rekey_moves_every_facet_and_counts_them(backend, scope_a):
    store_a = backend.open(scope_a)
    seed_profile(backend, scope_a, OLD, "t1")
    seed_profile(backend, scope_a, BYSTANDER, "t1")
    store_a.maintenance.register_backend_heartbeat(backend_id="hb-old", pid=1, started_at=time.time(), profile=OLD)
    counts = store_a.profile_identity.rekey_profile(OLD, NEW)
    # CONTRACT: one count per facet the store has, in one dict; the delivery ledger is a facet this store may lack (then its keys are absent).
    assert isinstance(counts, ProfileRekeyCounts)
    facts = counts.as_dict()
    assert {key: facts[key] for key in ("sessions_profile_name", "gateway_heartbeats_profile", "sessions_session_key", "sessions_origin_json", "gateway_routing")} == {
        "sessions_profile_name": 1, "gateway_heartbeats_profile": 1, "sessions_session_key": 1, "sessions_origin_json": 1, "gateway_routing": 2,
    }
    assert (facts["telegram_dm_topic_mode_profile_name"], facts["telegram_dm_topic_bindings_profile_name"], facts["telegram_dm_topic_bindings_session_key"]) == (0, 1, 1)
    new_key = profile_namespace(NEW) + f"{NS}:t1"
    after = keys_of(backend, scope_a, OLD, "t1", owner=NEW)
    # CONTRACT: the session's key, owner and origin, both routing scopes' keys, the payload's key and origin profile, and the binding all moved.
    assert after["session"] == (new_key, NEW, {"profile": NEW})
    assert after["main_keys"] == sorted([new_key, profile_namespace(BYSTANDER) + f"{NS}:t1"])
    assert after["alt_keys"] == sorted([profile_namespace(NEW) + f"{NS_ALT}:t1", profile_namespace(BYSTANDER) + f"{NS_ALT}:t1"])
    assert after["payloads"] == sorted([(new_key, NEW), (profile_namespace(BYSTANDER) + f"{NS}:t1", BYSTANDER)])
    assert after["binding_key"] == new_key
    assert store_a.routing.get_topic_binding(chat_id=f"chat-{OLD}", thread_id="thread-t1", profile_name=OLD) is None
    # CONTRACT: the moved heartbeat row is now the new name's.
    assert store_a.profile_identity.purge_profile(NEW).gateway_heartbeats == 1


def test_rekey_is_literal_prefix_matching_and_leaves_bystanders(backend, scope_a):
    store_a = backend.open(scope_a)
    seed_profile(backend, scope_a, OLD, "t1")
    seed_profile(backend, scope_a, BYSTANDER, "t1")
    store_a.profile_identity.rekey_profile(OLD, NEW)
    # CONTRACT: ``agent:alpha:`` is a literal prefix; ``alpha_x`` (an underscore, a LIKE wildcard elsewhere) is untouched.
    b_key = profile_namespace(BYSTANDER) + f"{NS}:t1"
    bystander = keys_of(backend, scope_a, BYSTANDER, "t1")
    assert bystander["session"] == (b_key, BYSTANDER, {"profile": BYSTANDER}) and bystander["binding_key"] == b_key
    # CONTRACT: a key merely CONTAINING the old namespace is not under it.
    odd = f"x:{profile_namespace(OLD)}y"
    store_a.routing.upsert_routing_entry(odd, _entry(odd, "other"), routing_scope=NS)
    assert store_a.profile_identity.rekey_profile(OLD, NEW).gateway_routing == 0
    assert odd in store_a.routing.load_routing_entries(routing_scope=NS)


def test_rekey_names_are_stripped_and_degenerate_names_are_no_ops(backend, scope_a):
    store_a = backend.open(scope_a)
    seed_profile(backend, scope_a, OLD, "t1")
    before = keys_of(backend, scope_a, OLD, "t1")
    # CONTRACT: empty or equal (after stripping) names return empty counts and touch nothing; nothing is refused, ``default`` included.
    for old, new in (("", NEW), (OLD, ""), (OLD, OLD), (f" {OLD} ", OLD), (None, NEW)):
        assert store_a.profile_identity.rekey_profile(old, new) == ProfileRekeyCounts()
        assert store_a.profile_identity.rekey_profile(old, new).as_dict() == {}
    for name in ("", "  ", None):
        assert store_a.profile_identity.purge_profile(name) == ProfilePurgeCounts()
    assert keys_of(backend, scope_a, OLD, "t1") == before
    assert store_a.profile_identity.rekey_profile("default", "other").sessions_session_key == 0
    # CONTRACT: padded names are stripped before matching.
    assert store_a.profile_identity.rekey_profile(f" {OLD} ", f" {NEW}\n").sessions_session_key == 1
    assert profile_namespace(f" {NEW} ") == "agent:beta:"


def test_rekey_is_idempotent_and_reversible(backend, scope_a):
    store_a = backend.open(scope_a)
    seed_profile(backend, scope_a, OLD, "t1")
    first = store_a.profile_identity.rekey_profile(OLD, NEW)
    assert first.sessions_session_key == 1
    # CONTRACT: repeating a completed rename counts zero everywhere; a name nothing holds counts zero, never an error.
    again = store_a.profile_identity.rekey_profile(OLD, NEW)
    assert set(again.as_dict()) == set(first.as_dict()) and set(again.as_dict().values()) == {0}
    assert set(store_a.profile_identity.rekey_profile("ghost", "phantom").as_dict().values()) == {0}
    # CONTRACT: the inverse call restores the identity with the same counts.
    assert store_a.profile_identity.rekey_profile(NEW, OLD) == first
    assert keys_of(backend, scope_a, OLD, "t1")["session"][0] == profile_namespace(OLD) + f"{NS}:t1"


@pytest.mark.parametrize("routing_scope", [NS, "42", "", "  "])
def test_rekey_routing_collision_is_typed_with_its_text_and_writes_nothing(backend, scope_a, routing_scope):
    store_a = backend.open(scope_a)
    seed_profile(backend, scope_a, OLD, "t1")
    target = profile_namespace(NEW) + "telegram:literal"
    for key in (profile_namespace(OLD) + "telegram:literal", target):
        store_a.routing.upsert_routing_entry(key, _entry(key, "squatter"), routing_scope=routing_scope)
    before = keys_of(backend, scope_a, OLD, "t1")
    # CONTRACT: the collision refuses with ProfileIdentityCollision (a Conflict and a ValueError) carrying its text...
    with pytest.raises(ProfileIdentityCollision) as caught:
        store_a.profile_identity.rekey_profile(OLD, NEW)
    assert isinstance(caught.value, Conflict) and isinstance(caught.value, ValueError)
    assert str(caught.value) == f"profile routing collision in scope {routing_scope!r}: {target!r}"
    # ...and NOTHING moved (atomic per store).
    assert keys_of(backend, scope_a, OLD, "t1") == before
    assert json.loads(store_a.routing.load_routing_entries(routing_scope=routing_scope)[target])["session_id"] == "squatter"


def test_rekey_topic_binding_collision_writes_nothing(backend, scope_a):
    store_a = backend.open(scope_a)
    seed_profile(backend, scope_a, OLD, "t1")
    store_a.sessions.create(NewSession(session_id=SessionId("squatter"), source=NS))
    store_a.routing.bind_topic(chat_id=f"chat-{OLD}", thread_id="thread-t1", user_id="u2", session_key="agent:beta:telegram:sq", session_id="squatter", profile_name=NEW)
    before = keys_of(backend, scope_a, OLD, "t1")
    # CONTRACT: a binding the new name already holds for the same chat and thread refuses the rename before any write.
    with pytest.raises(ProfileIdentityCollision, match="profile identity collision in telegram_dm_topic_bindings"):
        store_a.profile_identity.rekey_profile(OLD, NEW)
    assert keys_of(backend, scope_a, OLD, "t1") == before


def test_purge_deletes_bookkeeping_keeps_sessions_and_is_idempotent(backend, scope_a):
    store_a = backend.open(scope_a)
    seed_profile(backend, scope_a, OLD, "t1")
    seed_profile(backend, scope_a, OLD, "t2")
    seed_profile(backend, scope_a, BYSTANDER, "t1")
    for backend_id, profile in (("hb-old", OLD), ("hb-other", "gamma"), ("hb-unowned", "")):
        store_a.maintenance.register_backend_heartbeat(backend_id=backend_id, pid=1, started_at=time.time(), profile=profile)
    counts = store_a.profile_identity.purge_profile(OLD)
    # CONTRACT: routing entries under the namespace in EVERY routing scope, the owner's heartbeat rows and topic bindings are gone.
    assert isinstance(counts, ProfilePurgeCounts)
    assert (counts.gateway_routing, counts.gateway_heartbeats, counts.telegram_dm_topic_mode, counts.telegram_dm_topic_bindings) == (4, 1, 0, 2)
    assert sorted(store_a.routing.load_routing_entries(routing_scope=NS)) == [profile_namespace(BYSTANDER) + f"{NS}:t1"]
    assert sorted(store_a.routing.load_routing_entries(routing_scope=NS_ALT)) == [profile_namespace(BYSTANDER) + f"{NS_ALT}:t1"]
    assert store_a.routing.get_topic_binding(chat_id=f"chat-{OLD}", thread_id="thread-t1", profile_name=OLD) is None
    assert store_a.routing.get_topic_binding(chat_id=f"chat-{BYSTANDER}", thread_id="thread-t1", profile_name=BYSTANDER) is not None
    assert store_a.maintenance.clear_backend_heartbeat("hb-other") is True and store_a.maintenance.clear_backend_heartbeat("hb-old") is False
    # CONTRACT: session rows are never deleted or altered by a purge (identity, not history).
    for tag in ("t1", "t2"):
        assert store_a.sessions.get(SessionId(f"{OLD}-{tag}")).session_key == profile_namespace(OLD) + f"{NS}:{tag}"
    # CONTRACT: idempotent; a name nothing holds purges to zeros, never an error.
    assert set(store_a.profile_identity.purge_profile(OLD).as_dict().values()) == {0}
    assert set(store_a.profile_identity.purge_profile("ghost").as_dict().values()) == {0}


def test_purge_after_rekey_finds_nothing_under_the_old_name(backend, scope_a):
    store_a = backend.open(scope_a)
    seed_profile(backend, scope_a, OLD, "t1")
    store_a.profile_identity.rekey_profile(OLD, NEW)
    # CONTRACT: rename then purge-the-old-name is a no-op; purge-the-new-name settles the moved rows.
    assert set(store_a.profile_identity.purge_profile(OLD).as_dict().values()) == {0}
    counts = store_a.profile_identity.purge_profile(NEW)
    assert (counts.gateway_routing, counts.telegram_dm_topic_bindings) == (2, 1)


def bind_receipts(store, profile: str, tag: str) -> tuple[SessionId, SessionId]:
    """One API binding and one local creation receipt minted by ``profile``: route and entry key under its namespace, origin naming it, ``profile_id`` the minting home."""
    epoch = begin(store)
    api_sid, local_sid = SessionId(f"api-{profile}-{tag}"), SessionId(f"local-{profile}-{tag}")
    route = profile_namespace(profile) + f"api_server:dm:{api_sid}"
    origin = {"platform": "api_server", "chat_id": api_sid, "user_id": "api", "chat_type": "dm", "profile": profile}
    entry = {"session_key": route, "session_id": api_sid, "created_at": STAMP, "updated_at": STAMP, "origin": origin}
    store.bindings.bind_api(epoch=epoch, binding=NewApiBinding(
        session_id=api_sid, route=route, storage_source="api_server", title=None, declared_key=None, caller_key=None, origin=origin, entry=entry,
        receipt={"profile_id": f"/homes/{profile}", "session_id": api_sid, "route": route, "entry": entry}, started_at=STARTED))
    route = profile_namespace(profile) + f"local:dm:{local_sid}"
    origin = {"platform": "local", "chat_id": local_sid, "user_id": "owner", "chat_type": "dm", "profile": profile}
    store.bindings.reserve(epoch=epoch, owner=None, binding=NewSessionBinding(
        profile_id=f"/homes/{profile}", principal_id="owner", request_id=f"req-{tag}", session_id=local_sid, route=route,
        entry={"session_key": route, "session_id": local_sid, "created_at": STAMP, "updated_at": STAMP, "origin": origin},
        policy={"source": "cli", "model": "model-a", "cwd": "/workspace", "request_json": "{}"}, created_source="cli"))
    return api_sid, local_sid


def _moved(receipt, profile: str):
    """``receipt`` as a rename to ``profile`` leaves it: route and entry key in the new namespace, origin naming the new name, every other field as stored."""
    route = profile_namespace(profile) + receipt.route.split(":", 2)[2]
    return dataclasses.replace(receipt, route=route, entry={**receipt.entry, "session_key": route, "origin": {**receipt.entry["origin"], "profile": profile}})


def test_rekey_moves_api_and_local_receipts_and_counts_them(backend, scope_a):
    store_a = backend.open(scope_a)
    api_sid, local_sid = bind_receipts(store_a, OLD, "t1")
    api_keep, local_keep = bind_receipts(store_a, BYSTANDER, "t1")
    api, local = store_a.bindings.api_binding(api_sid), store_a.bindings.receipt(local_sid)
    kept = (store_a.bindings.api_binding(api_keep), store_a.bindings.receipt(local_keep))
    counts = store_a.profile_identity.rekey_profile(OLD, NEW)
    # CONTRACT: each receipt's route and entry key move to the new namespace and its origin to the new name; profile_id (the minting home), the id and the lineage stay as stored.
    assert (counts.api_binding_receipts, counts.local_policy_receipts) == (1, 1)
    assert store_a.bindings.api_binding(api_sid) == _moved(api, NEW)
    assert store_a.bindings.receipt(local_sid) == _moved(local, NEW)
    assert (store_a.bindings.api_binding(api_sid).profile_id, store_a.bindings.receipt(local_sid).profile_id) == (f"/homes/{OLD}", f"/homes/{OLD}")
    # CONTRACT: another profile's receipts stay, ``alpha_x`` included (a whole-namespace match only).
    assert (store_a.bindings.api_binding(api_keep), store_a.bindings.receipt(local_keep)) == kept
    # CONTRACT: a repeated rename counts zero receipts and changes none.
    moved = (store_a.bindings.api_binding(api_sid), store_a.bindings.receipt(local_sid))
    again = store_a.profile_identity.rekey_profile(OLD, NEW)
    assert (again.api_binding_receipts, again.local_policy_receipts) == (0, 0)
    assert (store_a.bindings.api_binding(api_sid), store_a.bindings.receipt(local_sid)) == moved


def test_rekey_counts_receipts_even_when_none_are_stored(backend, scope_a):
    store_a = backend.open(scope_a)
    seed_profile(backend, scope_a, OLD, "t1")
    # CONTRACT: once the names are valid both receipt counts are present, zero when nothing moved.
    facts = store_a.profile_identity.rekey_profile(OLD, NEW).as_dict()
    assert (facts["api_binding_receipts"], facts["local_policy_receipts"]) == (0, 0)
    assert list(facts)[-3:] == ["gateway_routing", "api_binding_receipts", "local_policy_receipts"]


SENDER, SWEEPER = OwnerStamp(pid=11, started_at=111), OwnerStamp(pid=22, started_at=222)


def record_reply(store, obligation_id: str, session_key: str, profile: str | None) -> None:
    """One reply in the delivery ledger, owned by ``SENDER``."""
    store.coordination.record_delivery_obligation(obligation_id=obligation_id, session_key=session_key, platform=NS, chat_id="42",
                                                  thread_id=None, content="reply", adapter_profile=profile, owner=SENDER)


def recovered(store) -> dict[str, tuple[str, str]]:
    """The replies a sweep after ``SENDER`` died claims, as ``{id: (session_key, profile)}``."""
    claimed = store.coordination.sweep_recoverable_obligations(owner=SWEEPER, dead_owners=frozenset({RecordedOwner(SENDER.pid, SENDER.started_at)}))
    return {row.obligation_id: (row.session_key, row.profile) for row in claimed}


def test_rekey_moves_delivery_obligations_to_the_new_name(backend, scope_a):
    store_a = backend.open(scope_a)
    keep_key = profile_namespace(BYSTANDER) + f"{NS}:t1"
    record_reply(store_a, "reply-old", profile_namespace(OLD) + f"{NS}:t1", OLD)
    record_reply(store_a, "reply-keep", keep_key, BYSTANDER)
    for obligation_id in ("reply-old", "reply-keep"):
        store_a.coordination.mark_obligation_failed(obligation_id=obligation_id, error="send failed")
    counts = store_a.profile_identity.rekey_profile(OLD, NEW)
    # CONTRACT: a reply's owner tag and its session key move with the name, each counted.
    assert (counts.delivery_obligations_adapter_profile, counts.delivery_obligations_session_key) == (1, 1)
    # CONTRACT: the failed reply is the new name's retry now, and no longer the old name's.
    assert [row.obligation_id for row in store_a.coordination.list_runtime_retry_candidates(NS, profile=NEW, owner=SENDER)] == ["reply-old"]
    assert store_a.coordination.list_runtime_retry_candidates(NS, profile=OLD, owner=SENDER) == ()
    # CONTRACT: a repeated rename counts zero replies.
    again = store_a.profile_identity.rekey_profile(OLD, NEW)
    assert (again.delivery_obligations_adapter_profile, again.delivery_obligations_session_key) == (0, 0)
    # CONTRACT: a recovered reply carries the new key and name; ``alpha_x``'s reply keeps its own.
    assert recovered(store_a) == {"reply-old": (profile_namespace(NEW) + f"{NS}:t1", NEW), "reply-keep": (keep_key, BYSTANDER)}


def test_purge_abandons_unfinished_replies_and_leaves_delivered_history(backend, scope_a):
    store_a = backend.open(scope_a)
    key = profile_namespace(OLD) + f"{NS}:t1"
    record_reply(store_a, "reply-pending", key, OLD)
    record_reply(store_a, "reply-failed", key, OLD)
    store_a.coordination.mark_obligation_failed(obligation_id="reply-failed", error="send failed")
    record_reply(store_a, "reply-tagged", f"{NS}:dm:42", OLD)
    record_reply(store_a, "reply-keyed", key, None)
    record_reply(store_a, "reply-delivered", key, OLD)
    store_a.coordination.mark_obligation_delivered(obligation_id="reply-delivered")
    record_reply(store_a, "reply-keep", profile_namespace(BYSTANDER) + f"{NS}:t1", BYSTANDER)
    # CONTRACT: every unfinished reply the profile holds by owner tag OR key namespace is abandoned; a delivered one is not touched.
    assert store_a.profile_identity.purge_profile(OLD).delivery_obligations == 4
    # CONTRACT: an abandoned reply is neither recovered nor retried; another profile's reply still is.
    assert store_a.coordination.list_owned_failed_obligations(owner=SENDER) == ()
    assert recovered(store_a) == {"reply-keep": (profile_namespace(BYSTANDER) + f"{NS}:t1", BYSTANDER)}
    # CONTRACT: idempotent; abandoned and delivered rows count zero on a second purge.
    assert store_a.profile_identity.purge_profile(OLD).delivery_obligations == 0


def test_a_routes_only_purge_leaves_replies_and_heartbeats_that_name_the_profile(backend, scope_a):
    store_a = backend.open(scope_a)
    seed_profile(backend, scope_a, OLD, "t1")
    record_reply(store_a, "reply-pending", f"{NS}:dm:42", OLD)  # another agent's reply sent through OLD
    store_a.maintenance.register_backend_heartbeat(backend_id="hb-old", pid=1, started_at=time.time(), profile=OLD)
    counts = store_a.profile_identity.purge_profile(OLD, routes_only=True)
    # CONTRACT: only what a rekey onto the name collides with goes: routing and topic rows.
    assert (counts.gateway_routing, counts.telegram_dm_topic_bindings) == (2, 1)
    assert not counts.delivery_obligations and not counts.gateway_heartbeats
    assert recovered(store_a) == {"reply-pending": (f"{NS}:dm:42", OLD)}
    assert store_a.maintenance.clear_backend_heartbeat("hb-old") is True


def test_profile_identity_is_scope_isolated(backend, scope_a, scope_b):
    store_a = backend.open(scope_a)
    store_b = backend.open(scope_b)
    seed_profile(backend, scope_a, OLD, "t1")
    seed_profile(backend, scope_b, OLD, "t1")
    # CONTRACT: the handle names the STORE; the other store's identical identity is untouched by both verbs.
    store_a.profile_identity.rekey_profile(OLD, NEW)
    assert keys_of(backend, scope_b, OLD, "t1")["session"][0] == profile_namespace(OLD) + f"{NS}:t1"
    assert store_a.profile_identity.purge_profile(NEW).gateway_routing == 2
    assert keys_of(backend, scope_b, OLD, "t1")["binding_key"] == profile_namespace(OLD) + f"{NS}:t1"
    assert store_b.profile_identity.purge_profile(OLD).telegram_dm_topic_bindings == 1


def test_rehome_paths_rewrites_saved_media_paths_once_and_leaves_the_rest(backend, scope_a):
    """A profile copied to another home: its messages' paths under the old home move to the new one."""
    from persistence.conversation.messages import NewMessage
    store = backend.open(scope_a)
    sid = SessionId("media-1")
    store.sessions.create(NewSession(session_id=sid, source=NS))
    store.messages.append(sid, NewMessage(role="user", content="@image:/old/home/images/a.png\n\nwhat is it?"))
    store.messages.append(sid, NewMessage(role="assistant", content="A cat, in /elsewhere/images/a.png."))
    identity = store.profile_identity

    assert identity.rehome_paths({"/old/home/images/": "/new/home/images/", "": "/x/", "/same/": "/same/"}) == 1
    contents = [row.content for row in store.messages.read_transcript(sid)]
    assert contents == ["@image:/new/home/images/a.png\n\nwhat is it?", "A cat, in /elsewhere/images/a.png."]
    assert identity.rehome_paths({"/old/home/images/": "/new/home/images/"}) == 0


def test_rehome_paths_reaches_every_stored_copy_in_the_form_it_is_stored(backend, scope_a):
    """The replay copy moves with the shown one, and a path escaped inside structured content (a Windows
    home's backslashes, a non-ASCII home) matches like a plain one. The longest old text wins (a file
    named whole over its directory), each path of a list moves, and a home inside a longer path is not
    that home."""
    from persistence.conversation.messages import NewMessage
    store = backend.open(scope_a)
    sid = SessionId("media-2")
    store.sessions.create(NewSession(session_id=sid, source=NS))
    win, accented = "C:\\Users\\bob\\.hermes\\images\\", "/home/jos\u00e9/.hermes/images/"
    store.messages.append(sid, NewMessage(role="user", content=f"@image:{accented}a.png",
                                          api_content=f"[context]\n@image:{accented}a.png"))
    store.messages.append(sid, NewMessage(role="user", content=[
        {"type": "text", "text": f"see {win}My Pics\\b.png, {win}e.png; not /mnt/mirror{accented}d.png"},
        {"type": "image_url", "image_url": {"url": f"{accented}c.png"}}]))

    moves = {win: "/cloud/w/images/", f"{win}My Pics\\b.png": "/cloud/w/images/My Pics/b.png",
             accented: "/cloud/w/images/"}
    assert store.profile_identity.rehome_paths(moves) == 2
    rows = store.messages.read_transcript(sid)
    assert rows[0].content == "@image:/cloud/w/images/a.png"
    assert rows[0].api_content == "[context]\n@image:/cloud/w/images/a.png"
    assert rows[1].content == [{"type": "text", "text": f"see /cloud/w/images/My Pics/b.png, /cloud/w/images/e.png; not /mnt/mirror{accented}d.png"},
                               {"type": "image_url", "image_url": {"url": "/cloud/w/images/c.png"}}]


def test_rekey_repins_the_receiving_bot_in_every_namespace(backend, scope_a):
    """Regression for #155001: a route pinned to the renamed profile's bot keeps naming the old bot, so
    every async completion on it is held as "not connected" forever. The pin follows the rename in the
    old namespace AND on a chat that bot received for another profile; another bot's pin stays."""
    store_a = backend.open(scope_a)
    chats = {"own": (OLD, OLD), "routed": ("satellite", OLD), "other": ("satellite", BYSTANDER)}
    for sid, (runtime, bot) in chats.items():
        key = profile_namespace(runtime) + f"{NS}:{sid}"
        store_a.sessions.create(NewSession(session_id=SessionId(sid), source=NS, session_key=key, profile_name=runtime,
                                           origin={"profile": runtime}, transport_profile=bot))
        store_a.routing.upsert_routing_entry(key, json.dumps({"session_key": key, "session_id": sid, "transport_profile": bot,
                                                              "origin": {"platform": NS, "chat_id": sid, "profile": runtime}}), routing_scope=NS)
    facts = store_a.profile_identity.rekey_profile(OLD, NEW).as_dict()
    # CONTRACT: the routing payload and the session column follow the rename wherever they name the old bot.
    routes = {json.loads(text)["session_id"]: (key, json.loads(text)["transport_profile"])
              for key, text in store_a.routing.load_routing_entries(routing_scope=NS).items()}
    assert routes == {
        "own": (profile_namespace(NEW) + f"{NS}:own", NEW),
        "routed": (profile_namespace("satellite") + f"{NS}:routed", NEW),
        "other": (profile_namespace("satellite") + f"{NS}:other", BYSTANDER),
    }
    assert {sid: store_a.sessions.get(SessionId(sid)).transport_profile for sid in chats} == {"own": NEW, "routed": NEW, "other": BYSTANDER}
    # CONTRACT: entries moved out of the namespace and pins rewritten are counted apart.
    assert {key: facts.get(key) for key in ("sessions_transport_profile", "gateway_routing", "gateway_routing_transport_profile")} == {
        "sessions_transport_profile": 2, "gateway_routing": 1, "gateway_routing_transport_profile": 2}
