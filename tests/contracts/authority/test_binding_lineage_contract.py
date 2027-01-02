"""Contract cases for the local lineage verbs of ``SessionBindingRepository``.

A local session's receipt names its current target and the lineage of its physical segments; ``/new`` (``reset_target``) and compression move both. Each case pins one verb's behaviour through the public verbs.
"""

from __future__ import annotations

import json


from persistence import SessionId
from persistence.authority.bindings import local_session_id
from persistence.conversation.messages import ConversationPeer, NewMessage
from persistence.conversation.sessions import NewSession
from tests.contracts.authority.test_bindings_contract import assert_refusal, begin, make_binding

PRINCIPAL = "user-1"


def _local(store, request_id: str = "req-L"):
    """A freshly reserved local session with a derived id; returns ``(epoch, session_id, binding)``."""
    epoch = begin(store)
    sid = local_session_id("default", PRINCIPAL, request_id)
    binding = make_binding(sid, route="route-" + request_id, request_id=request_id)
    store.bindings.reserve(epoch=epoch, binding=binding, owner=None)
    return epoch, SessionId(sid), binding


def _reset(store, epoch, parent: str, child: str, binding) -> None:
    store.bindings.reset_target(epoch=epoch, parent_session_id=SessionId(parent), entry={**dict(binding.entry), "session_id": child})


def _untracked_step(store, parent: str, child: str, owner: str, route: str) -> None:
    """A compression step a receipt-unaware writer published: the child copies the route columns and the parent ends by compression."""
    store.sessions.create(NewSession(session_id=SessionId(child), source="cli", parent_session_id=SessionId(parent),
                                     session_key=route, chat_id=owner, user_id=PRINCIPAL))
    store.sessions.end(SessionId(parent), "compression")


def test_reset_target_moves_the_receipt_and_route_to_the_child(backend, scope_a):
    # CONTRACT: ``reset_target``: a child row resets from the parent, the parent ends session_reset, the receipt's entry and lineage and the route move to the child.
    store_a = backend.open(scope_a)
    epoch, sid, binding = _local(store_a)
    _reset(store_a, epoch, sid, "seg-2", binding)
    receipt = store_a.bindings.receipt(sid)
    assert (receipt.current_target, receipt.lineage) == ("seg-2", (sid, "seg-2"))
    parent, child = store_a.sessions.get(sid), store_a.sessions.get(SessionId("seg-2"))
    assert (parent.end_reason, child.parent_session_id, child.session_key, child.chat_id) == ("session_reset", sid, binding.route, sid)
    assert json.loads(store_a.routing.load_routing_entries()[binding.route])["session_id"] == "seg-2"
    assert store_a.bindings.validate_lineage(receipt) == "seg-2"


def test_reset_target_refusals(backend, scope_a):
    # CONTRACT: a missing parent or one ended by compression is admission_conflict; a parent without an owner receipt is storage_unavailable; a parent that is not the receipt's tip is admission_conflict.
    store_a = backend.open(scope_a)
    epoch, sid, binding = _local(store_a)
    assert_refusal(lambda: _reset(store_a, epoch, "missing", "x", binding), "admission_conflict")
    store_a.sessions.create(NewSession(session_id=SessionId("plain"), source="cli", chat_id="nobody"))
    assert_refusal(lambda: _reset(store_a, epoch, "plain", "x", binding), "storage_unavailable")
    _reset(store_a, epoch, sid, "seg-2", binding)
    assert_refusal(lambda: _reset(store_a, epoch, sid, "seg-3", binding), "admission_conflict")
    assert store_a.sessions.get(SessionId("seg-3")) is None


def test_lineage_owner_and_conversation_ids_follow_the_receipt(backend, scope_a):
    # CONTRACT: a segment carries its owner as chat_id and is in the owner's lineage; anything else owns itself.
    store_a = backend.open(scope_a)
    epoch, sid, binding = _local(store_a)
    _reset(store_a, epoch, sid, "seg-2", binding)
    assert store_a.bindings.lineage_owner(SessionId("seg-2")) == sid
    assert store_a.bindings.lineage_owner(sid) == sid
    store_a.sessions.create(NewSession(session_id=SessionId("copied"), source="cli", chat_id=sid))
    assert store_a.bindings.lineage_owner(SessionId("copied")) == "copied"
    assert store_a.bindings.conversation_ids(SessionId("seg-2")) == [sid, "seg-2"]
    assert store_a.bindings.conversation_ids(SessionId("copied")) == ["copied"]


def test_delete_owner_names_the_owner_and_who_its_receipt_names(backend, scope_a):
    # CONTRACT: ``delete_owner``: the owner a delete answers for with the principal and route its stored receipt names (both None without a readable one); a row a readable receipt's lineage leaves out owns itself.
    store_a = backend.open(scope_a)
    epoch, sid, binding = _local(store_a)
    _reset(store_a, epoch, sid, "seg-2", binding)
    named = store_a.bindings.delete_owner(SessionId("seg-2"))
    assert (named.owner, named.principal_id, named.route) == (sid, binding.principal_id, binding.route)
    store_a.sessions.create(NewSession(session_id=SessionId("plain"), source="cli"))
    plain = store_a.bindings.delete_owner(SessionId("plain"))
    assert (plain.owner, plain.principal_id, plain.route) == ("plain", None, None)
    # A fork carrying the owner's id that a readable receipt's lineage leaves out stays its own.
    store_a.sessions.create(NewSession(session_id=SessionId("copied"), source="cli", chat_id=sid))
    assert store_a.bindings.delete_owner(SessionId("copied")).owner == "copied"


def test_marks_ids_and_lineages(backend, scope_a):
    # CONTRACT: ``binding_marks`` reads both markers and the lineage owner only when asked and marked; ``local_session_ids`` lists receipt ids; ``list_lineages`` skips a receipt without a list lineage.
    store_a = backend.open(scope_a)
    epoch, sid, binding = _local(store_a)
    marks = store_a.bindings.binding_marks(sid, lineage_of=sid)
    assert (marks.policy, marks.legacy, marks.lineage_owner) == (True, False, sid)
    unmarked = store_a.bindings.binding_marks(SessionId("other"), lineage_of=sid)
    assert (unmarked.policy, unmarked.legacy, unmarked.lineage_owner) == (False, False, None)
    assert store_a.bindings.local_session_ids() == [sid]
    assert store_a.bindings.list_lineages() == []
    _reset(store_a, epoch, sid, "seg-2", binding)
    lineages = store_a.bindings.list_lineages()
    assert [(item.owner, item.lineage) for item in lineages] == [(sid, (sid, "seg-2"))]


def test_acp_session_targets_follow_the_receipts_target(backend, scope_a):
    # CONTRACT: ``acp_session_targets`` names each ACP receipt's CURRENT target: a ``/new`` reset moves the
    # pair to the child segment, and a receipt of another source never appears. ``end_idle`` with
    # ``require_current_target`` stamps only the row the receipt still names, so a sweep that read the pair
    # before a ``/new`` leaves the target it no longer names open (#180415).
    store_a = backend.open(scope_a)
    epoch, _sid, _binding = _local(store_a)
    assert store_a.bindings.acp_session_targets() == []
    acp = local_session_id("default", PRINCIPAL, "req-acp")
    store_a.bindings.reserve(epoch=epoch, binding=make_binding(acp, route="route-acp", request_id="req-acp",
                                                              policy={"source": "acp"}, created_source="acp"), owner=None)
    assert store_a.bindings.acp_session_targets() == [(SessionId(acp), SessionId(acp))]
    _reset(store_a, epoch, acp, "seg-acp-2", store_a.bindings.receipt(SessionId(acp)))
    assert store_a.bindings.acp_session_targets() == [(SessionId(acp), SessionId("seg-acp-2"))]
    assert store_a.bindings.end_idle(epoch=epoch, session_id=SessionId(acp), target_id=_sid,
                                     reason="acp_disconnect", require_current_target=True) == 0
    assert store_a.sessions.get(_sid).end_reason is None
    assert store_a.bindings.end_idle(epoch=epoch, session_id=SessionId(acp), target_id=SessionId("seg-acp-2"),
                                     reason="acp_disconnect", require_current_target=True) == 1
    assert store_a.sessions.get(SessionId("seg-acp-2")).end_reason == "acp_disconnect"


def test_validate_lineage_refuses_receipts_the_rows_do_not_support(backend, scope_a):
    # CONTRACT: ``validate_lineage``: the id must be the local identity, the lineage must run from the root to the target through real hops, and the tip must have no compression step.
    store_a = backend.open(scope_a)
    epoch, sid, binding = _local(store_a)
    receipt = store_a.bindings.receipt(sid)
    assert store_a.bindings.validate_lineage(receipt) == sid
    store_a.bindings.reserve(epoch=epoch, binding=make_binding("not-derived", route="r-nd"), owner=None)
    assert_refusal(lambda: store_a.bindings.validate_lineage(store_a.bindings.receipt(SessionId("not-derived"))), "storage_unavailable")
    from dataclasses import replace

    for broken in (replace(receipt, lineage=()), replace(receipt, lineage=(sid, sid)), replace(receipt, lineage=(SessionId("x"),)),
                   replace(receipt, lineage=(sid, SessionId("seg-ghost")), entry={**dict(receipt.entry), "session_id": "seg-ghost"})):
        assert_refusal(lambda broken=broken: store_a.bindings.validate_lineage(broken), "storage_unavailable")
    _untracked_step(store_a, sid, "cmp-1", sid, binding.route)
    assert_refusal(lambda: store_a.bindings.validate_lineage(store_a.bindings.receipt(sid)), "storage_unavailable")


def test_move_local_routes_moves_one_profiles_local_conversations_whole(backend, scope_a):
    # CONTRACT: ``move_local_routes``: the receipt, every segment and the route entry take the new namespace's key and origin profile, there and back; a receipt of a third profile and a key that is not a local one stay as they are; a stale epoch is refused.
    store_a = backend.open(scope_a)
    epoch = begin(store_a)

    def reserve(request_id: str, namespace: str, profile: str | None = None) -> SessionId:
        sid = local_session_id("default", PRINCIPAL, request_id)
        binding = make_binding(sid, route=f"agent:{namespace}:local:dm:{sid}", request_id=request_id)
        if profile is not None:
            binding.entry["origin"]["profile"] = profile
        store_a.bindings.reserve(epoch=epoch, binding=binding, owner=None)
        return SessionId(sid)

    def stored(sid: SessionId):
        receipt = store_a.bindings.receipt(sid)
        rows = [store_a.sessions.get(segment) for segment in receipt.lineage]
        return receipt.route, receipt.entry["session_key"], receipt.entry["origin"].get("profile"), {
            (row.session_key, (row.origin or {}).get("profile")) for row in rows}

    chat, foreign, named = reserve("chat", "main"), reserve("foreign", "main", "beta"), reserve("named", "beta", "beta")
    _reset(store_a, epoch, chat, "seg-2", store_a.bindings.receipt(chat))
    store_a.sessions.create(NewSession(session_id=SessionId("tg"), source="telegram", session_key="agent:main:telegram:dm:42", chat_id="42"))
    untouched = stored(foreign), stored(named)
    assert_refusal(lambda: store_a.bindings.move_local_routes(epoch=epoch + 1, old_name="default", new_name="work"), "stale_epoch")
    for old_name, new_name, namespace, profile in (("default", "work", "work", "work"), ("work", "default", "main", None)):
        assert store_a.bindings.move_local_routes(epoch=epoch, old_name=old_name, new_name=new_name) == 1
        assert store_a.bindings.move_local_routes(epoch=epoch, old_name=old_name, new_name=new_name) == 0
        key = f"agent:{namespace}:local:dm:{chat}"
        assert stored(chat) == (key, key, profile, {(key, profile)})
        routes = store_a.routing.load_routing_entries()
        assert json.loads(routes[key])["session_id"] == "seg-2"
        assert sum(str(chat) in route for route in routes) == 1
        assert store_a.bindings.validate_lineage(store_a.bindings.receipt(chat)) == "seg-2"
        assert (stored(foreign), stored(named)) == untouched
        assert store_a.sessions.get(SessionId("tg")).session_key == "agent:main:telegram:dm:42"


def test_move_local_routes_takes_the_chats_automation_rows_along(backend, scope_a):
    # CONTRACT: ``move_local_routes``: the conversation's admissions under its old automation principal take the new one, their descriptor's route and digest with it, so an exact retry under the new key replays; a row under any other principal stays.
    store_a = backend.open(scope_a)
    epoch = begin(store_a)
    sid = local_session_id("default", PRINCIPAL, "chat")
    old, new = f"agent:main:local:dm:{sid}", f"agent:work:local:dm:{sid}"
    store_a.bindings.reserve(epoch=epoch, binding=make_binding(sid, route=old, request_id="chat"), owner=None)

    def admit(key: str, request_id: str):
        return store_a.admissions.admit(epoch=epoch, principal_id="automation:" + key, session_id=sid, request_id=request_id,
                                        payload={"text": "x", "local_automation_v1": {"route": key, "owner": sid}})

    own, foreign = admit(old, "own")[0], admit(f"agent:beta:local:dm:{sid}", "foreign")[0]
    assert store_a.bindings.move_local_routes(epoch=epoch, old_name="default", new_name="work") == 1
    replay, created = admit(new, "own")
    assert (replay.admission_id, replay.payload["local_automation_v1"]["route"], created) == (own.admission_id, new, False)
    kept = store_a.admissions.get(admission_id=foreign.admission_id)
    assert (kept.principal_id, kept.payload) == (foreign.principal_id, foreign.payload)


def test_move_local_routes_takes_the_reset_count_along(backend, scope_a):
    # CONTRACT: ``move_local_routes``: the conversation generation of the old key goes on under the new one and is gone from the old.
    store_a = backend.open(scope_a)
    epoch = begin(store_a)
    chat = SessionId(local_session_id("default", PRINCIPAL, "chat"))
    keys = {name: f"agent:{namespace}:local:dm:{chat}" for name, namespace in (("default", "main"), ("work", "work"))}
    store_a.bindings.reserve(epoch=epoch, binding=make_binding(chat, route=keys["default"], request_id="chat"), owner=None)
    source = store_a.sessions.get(chat).source

    def counts():
        return {name: store_a.messages.latest_conversation_boundary(ConversationPeer(key, source)) for name, key in keys.items()}

    parent = str(chat)
    for count, (here, there) in enumerate((("default", "work"), ("work", "default"), ("default", "work")), start=1):
        _reset(store_a, epoch, parent, f"seg-{count}", store_a.bindings.receipt(chat))
        parent = f"seg-{count}"
        assert counts() == {here: count, there: None}
        assert store_a.bindings.move_local_routes(epoch=epoch, old_name=here, new_name=there) == 1
        assert counts() == {here: None, there: count}


def test_yolo_choice_is_recorded_and_an_unrecorded_one_moves_as_off(backend, scope_a):
    # CONTRACT: ``record_yolo`` stores the choice in the receipt, beside its entry, and None removes it; no receipt, no write; a stale epoch is refused. ``move_local_routes`` keeps a recorded choice and records OFF where there is none.
    store_a = backend.open(scope_a)
    epoch = begin(store_a)
    chats = {}
    for name, choice in (("on", True), ("off", False), ("none", None)):
        chats[name] = sid = SessionId(local_session_id("default", PRINCIPAL, name))
        store_a.bindings.reserve(epoch=epoch, binding=make_binding(sid, route=f"agent:main:local:dm:{sid}", request_id=name), owner=None)
        store_a.bindings.record_yolo(epoch=epoch, session_id=sid, enabled=True)
        store_a.bindings.record_yolo(epoch=epoch, session_id=sid, enabled=choice)

    def recorded(namespace: str):
        assert all(store_a.bindings.receipt(sid).route == f"agent:{namespace}:local:dm:{sid}" for sid in chats.values())
        return {name: store_a.bindings.receipt(sid).yolo for name, sid in chats.items()}

    assert recorded("main") == {"on": True, "off": False, "none": None}
    store_a.bindings.record_yolo(epoch=epoch, session_id=SessionId("nobody"), enabled=True)
    assert_refusal(lambda: store_a.bindings.record_yolo(epoch=epoch + 1, session_id=chats["off"], enabled=True), "stale_epoch")
    assert store_a.bindings.move_local_routes(epoch=epoch, old_name="default", new_name="work") == 3
    assert recorded("work") == {"on": True, "off": False, "none": False}
    routes = store_a.routing.load_routing_entries()
    assert {name: json.loads(routes[f"agent:work:local:dm:{sid}"])["yolo_toggle"] for name, sid in chats.items()} == recorded("work")


def test_adopt_untracked_compression_appends_the_steps_once(backend, scope_a):
    # CONTRACT: ``adopt_untracked_compression``: steps carrying the receipt's route, owner and principal are appended and the receipt, route and target move to the last; a stale ``expected`` or nothing adoptable writes nothing.
    store_a = backend.open(scope_a)
    epoch, sid, binding = _local(store_a)
    receipt = store_a.bindings.receipt(sid)
    assert store_a.bindings.compression_adoptable(receipt) is False
    _untracked_step(store_a, sid, "cmp-1", sid, binding.route)
    _untracked_step(store_a, "cmp-1", "cmp-2", sid, binding.route)
    assert store_a.bindings.compression_adoptable(receipt) is True
    from dataclasses import replace

    store_a.bindings.adopt_untracked_compression(epoch=epoch, session_id=sid, expected=replace(receipt, route="stale"))
    assert store_a.bindings.receipt(sid) == receipt
    store_a.bindings.adopt_untracked_compression(epoch=epoch, session_id=sid, expected=receipt)
    adopted = store_a.bindings.receipt(sid)
    assert (adopted.current_target, adopted.lineage) == ("cmp-2", (sid, "cmp-1", "cmp-2"))
    assert json.loads(store_a.routing.load_routing_entries()[binding.route])["session_id"] == "cmp-2"
    assert store_a.bindings.validate_lineage(adopted) == "cmp-2"
    assert store_a.bindings.compression_adoptable(adopted) is False


def test_restorable_judges_the_receipt_as_a_restore_would_commit_it(backend, scope_a):
    # CONTRACT: ``restorable``: the passed receipt with any adoptable compression steps appended and its target moved to the last, validated, in one read that writes nothing; a receipt that does not validate refuses as ``validate_lineage`` does.
    store_a = backend.open(scope_a)
    epoch, sid, binding = _local(store_a)
    receipt = store_a.bindings.receipt(sid)
    assert store_a.bindings.restorable(receipt) == receipt
    _untracked_step(store_a, sid, "cmp-1", sid, binding.route)
    _untracked_step(store_a, "cmp-1", "cmp-2", sid, binding.route)
    judged = store_a.bindings.restorable(receipt)
    assert (judged.current_target, judged.lineage) == ("cmp-2", (sid, "cmp-1", "cmp-2"))
    assert store_a.bindings.receipt(sid) == receipt
    assert json.loads(store_a.routing.load_routing_entries()[binding.route])["session_id"] == sid
    store_a.bindings.adopt_untracked_compression(epoch=epoch, session_id=sid, expected=receipt)
    assert store_a.bindings.receipt(sid) == judged
    store_a.bindings.reserve(epoch=epoch, binding=make_binding("not-derived", route="r-nd"), owner=None)
    assert_refusal(lambda: store_a.bindings.restorable(store_a.bindings.receipt(SessionId("not-derived"))), "storage_unavailable")
    from dataclasses import replace

    assert_refusal(lambda: store_a.bindings.restorable(replace(judged, lineage=(sid, SessionId("cmp-2")))), "storage_unavailable")


def test_compression_steps_of_another_identity_are_not_adoptable(backend, scope_a):
    store_a = backend.open(scope_a)
    _epoch, sid, binding = _local(store_a)
    _untracked_step(store_a, sid, "cmp-x", "someone", binding.route)
    assert store_a.bindings.compression_adoptable(store_a.bindings.receipt(sid)) is False


def test_end_idle_stamps_only_an_idle_open_target(backend, scope_a):
    # CONTRACT: ``end_idle``: 0 for an ended row; 1 for the idle open target, stamped with the reason.
    store_a = backend.open(scope_a)
    epoch, sid, _binding = _local(store_a)
    assert store_a.bindings.end_idle(epoch=epoch, session_id=sid, target_id=sid, reason="acp_idle") == 1
    assert store_a.sessions.get(sid).end_reason == "acp_idle"
    assert store_a.bindings.end_idle(epoch=epoch, session_id=sid, target_id=sid, reason="acp_idle") == 0
    assert store_a.bindings.end_idle(epoch=epoch, session_id=sid, target_id=SessionId("missing"), reason="x") == 0


def test_explicit_close_supersedes_orphan_without_ending_twice(backend, scope_a):
    # CONTRACT: ``end_idle``: a row a reaper ended keeps its end time, and a later deliberate close rewrites only the reason, reporting nothing stamped so the close's finalization does not repeat.
    store_a = backend.open(scope_a)
    epoch, sid, _binding = _local(store_a)
    store_a.sessions.end(sid, "ws_orphan_reap")
    ended_at = store_a.sessions.get(sid).ended_at
    assert store_a.bindings.end_idle(epoch=epoch, session_id=sid, target_id=sid, reason="cli_close") == 0
    row = store_a.sessions.get(sid)
    assert (row.end_reason, row.ended_at) == ("cli_close", ended_at)
    # A reaper stamp of its own never rewrites a close someone made.
    assert store_a.bindings.end_idle(epoch=epoch, session_id=sid, target_id=sid, reason="startup_orphan_reap") == 0
    assert store_a.sessions.get(sid).end_reason == "cli_close"


def test_target_has_history_counts_messages_and_children(backend, scope_a):
    # CONTRACT: a transcript row or a child session is history.
    store_a = backend.open(scope_a)
    for sid in ("h-empty", "h-msg", "h-parent"):
        store_a.sessions.create(NewSession(session_id=SessionId(sid), source="cli"))
    store_a.messages.append(SessionId("h-msg"), NewMessage(role="user", content="hi"))
    store_a.sessions.create(NewSession(session_id=SessionId("h-child"), source="cli", parent_session_id=SessionId("h-parent")))
    assert [store_a.bindings.target_has_history(sid) for sid in ("h-empty", "h-msg", "h-parent", "nowhere")] == [False, True, True, False]


def test_record_peer_with_ancestors_hands_a_moved_conversation_to_a_messaging_lane(backend, scope_a):
    # CONTRACT: ``record_session_peer(include_compression_ancestors=True)``: when the caller says the source names a messaging platform, a receipt whose current target the stamp moved is retired in the same write, its earlier segments take the lane's identity and the title follows the head; otherwise the receipt stays.
    store_a = backend.open(scope_a)
    epoch, sid, binding = _local(store_a)
    _reset(store_a, epoch, sid, "seg-2", binding)
    store_a.sessions.set_title(sid, "Named chat")
    peer = {"source": "telegram", "session_key": "agent:main:telegram:dm:1", "chat_id": "1", "include_compression_ancestors": True}
    store_a.routing.record_session_peer("seg-2", **peer)
    assert store_a.bindings.receipt(sid).current_target == "seg-2"
    assert store_a.sessions.get(sid).session_key == binding.route
    store_a.routing.record_session_peer("seg-2", **peer, messaging_lane=True)
    assert_refusal(lambda: store_a.bindings.receipt(sid), "storage_unavailable")
    owner_row = store_a.sessions.get(sid)
    assert (owner_row.session_key, owner_row.source, owner_row.chat_id) == ("agent:main:telegram:dm:1", "telegram", "1")
    assert store_a.sessions.get(SessionId("seg-2")).title == "Named chat"
