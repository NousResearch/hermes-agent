"""A Bot renamed after its Group Chat was created answers to its new name, and replay never moves.

Mentions are resolved once, against the live roster, when a message is written; the log keeps who it
addressed, so planning, publication, lead routing and the auto router replay the same answer after any
later rename.
"""

from __future__ import annotations

from pathlib import Path

import hermes_yaml as yaml
import pytest

from gateway import hosted_room_discussion as discussion
from gateway import hosted_room_lead as lead_routing
from gateway import hosted_rooms
from gateway.hosted_room_context import post_scheduled_message
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_service import HostedRoomService

ROOM_ID = "live-title-room"
PEER = {"kind": "peer", "peer_id": "gw-remote", "installation_id": "gw-remote", "profile": "coder",
        "capability_digest": "b" * 64}


def _member(member_id: str, handle: str, display_name: str = "") -> discussion.DiscussionMember:
    return discussion.DiscussionMember(
        member_id=member_id, profile=member_id, handle=handle, display_name=display_name,
        target={"kind": "local", "profile": member_id})


def _ids(text: str, members) -> list[str]:
    payload = {"text": text, **discussion.mention_fields(text, members)}
    return [member.member_id for member in discussion.addressed_members(payload, members, default_all=False)]


def _user_event(payload: dict, *, seq: int = 1) -> discussion._ValidatedEvent:
    return discussion._ValidatedEvent(
        raw={}, seq=seq, event_id=f"u{seq}", kind="message.user", actor={"kind": "user", "id": "desktop"},
        payload=payload)


def _write_profile(home: Path, profile: str, data: dict) -> None:
    profile_dir = home if profile == "default" else home / "profiles" / profile
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "profile.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def _title(home: Path, profile: str, title: str) -> None:
    _write_profile(home, profile, {"ui_meta": {"hermes-bots": {"title": title}}})


CODE_MEMBERS = (_member("m_code", "coder", "Code Master"), _member("m_res", "researcher", "Research Buddy"))


@pytest.mark.parametrize(("text", "expected"), [
    ("@research-buddy check this", ["m_res"]),
    ("@researchbuddy check this", ["m_res"]),
    ("@Research-Buddy check this", ["m_res"]),
    ("@code-master 확인해줘", ["m_code"]),
    ("@coder check this", ["m_code"]),
    # main's token stops at the first character outside [A-Za-z0-9._:-], so a particle never blocks a mention.
    ("@coder가 고쳐줘", ["m_code"]),
    ("@research-buddy에게 물어봐", ["m_res"]),
    # main reads someone@coder as a mention (its token has no left boundary); a title alias reads the same way.
    ("mail someone@coder", ["m_code"]),
    # Neither a title written out nor one outside ASCII is a token: those Bots are mentioned by @handle.
    ("@Research Buddy check this", []),
    ("@research-buddy: check", []),
])
def test_mentions_read_main_tokens_as_handles_then_ascii_title_aliases(text, expected):
    assert _ids(text, CODE_MEMBERS) == expected


def test_a_unicode_title_has_no_alias_and_is_mentioned_by_its_handle():
    members = (_member("m_b", "builder", "빌더"), _member("m_c", "coder", "Code 코드"))
    assert discussion.mention_display_aliases("빌더") == ()
    assert discussion.mention_display_aliases("Code 코드") == ("code",)
    assert _ids("@빌더 확인", members) == []
    assert _ids("@builder 확인", members) == ["m_b"]
    assert _ids("@code 확인", members) == ["m_c"]


def test_main_handle_takes_precedence_over_a_title_alias():
    members = (_member("m_code", "code"), _member("m_rev", "reviewer", "Code"), _member("m_ops", "ops", "Reviewer"))
    # Every token main resolves keeps its member, whatever title another Bot carries.
    assert _ids("@code look", members) == ["m_code"]
    assert _ids("@reviewer look", members) == ["m_rev"]
    # main's re.IGNORECASE edge cases stay: the Kelvin sign reads as k, the long s as s.
    assert _ids("@\u212Aoder", (_member("m_k", "koder"), _member("m_x", "x"))) == ["m_k"]
    assert _ids("@re\u017Fearch-buddy", CODE_MEMBERS) == ["m_res"]


def test_shared_or_reserved_titles_never_guess():
    members = (_member("m_a", "alpha", "Shared Bot"), _member("m_c", "gamma", "Shared Bot"),
               _member("m_d", "delta", "Everyone"), _member("m_u", "bot-u", "User"), _member("m_h", "bot-h", "Hermes"))
    assert _ids("@shared-bot ping", members) == []
    assert len(_ids("@everyone ping", members)) == len(members)
    # @user, @all, @everyone and @hermes keep their meaning: no title takes them.
    assert _ids("@user ping", members) == []
    assert discussion.mention_display_aliases("User") == discussion.mention_display_aliases("Hermes") == ()


def test_recorded_mentions_replay_without_reading_display_names():
    members = (_member("m_code", "coder", "Builder"), _member("m_rev", "reviewer", "Fixer"))
    recorded = {"text": "@fixer 고쳐줘", "thread_id": "t1", "mentioned_member_ids": ["m_code"]}
    assert [m.member_id for m in discussion.addressed_members(recorded, members, default_all=True)] == ["m_code"]
    # Written before mentions were recorded: handles only, exactly as earlier gateways routed it.
    legacy = {"text": "@fixer @coder가 고쳐줘", "thread_id": "t1"}
    assert [m.member_id for m in discussion.addressed_members(legacy, members, default_all=False)] == ["m_code"]
    assert discussion.addressed_members({"text": "@fixer", "thread_id": "t1"}, members, default_all=False) == ()


def test_only_the_gateway_records_mentions():
    with pytest.raises(discussion.DiscussionValidationError):
        discussion.validate_user_payload(
            {"text": "@a", "thread_id": "t1", "mentioned_member_ids": ["m_rev"]})
    room = discussion.DiscussionRoom("r1", "Team", CODE_MEMBERS, "gw-1", 1)
    raw = {"room_id": "r1", "seq": 1, "event_id": "u1", "kind": "message.user",
           "actor": {"kind": "user", "id": "desktop"}, "payload": {"text": "@x", "thread_id": "t1"}}
    with pytest.raises(discussion.DiscussionValidationError):
        discussion._validate_event(
            {**raw, "payload": {**raw["payload"], "mention_spans": [[0, 2, "m_code"]]}}, room=room, previous_seq=0)
    event = discussion._validate_event(
        {**raw, "payload": {**raw["payload"], "mentioned_member_ids": ["m_code"]}},
        room=room, previous_seq=0)
    assert event.payload["mentioned_member_ids"] == ["m_code"]


def test_lead_routing_reads_recorded_mentions():
    room = discussion.DiscussionRoom(
        "r1", "Team", (_member("m_lead", "lead", "Team Lead"), _member("m_code", "coder", "Code Reviewer")), "gw-1", 1)
    addressed = _user_event({"text": "@code-reviewer 이거 봐줘", "thread_id": "t1",
                             **discussion.mention_fields("@code-reviewer 이거 봐줘", room.members)})
    unaddressed = _user_event({"text": "누가 맡아줄래?", "thread_id": "t2",
                               **discussion.mention_fields("누가 맡아줄래?", room.members)}, seq=2)
    assert addressed.payload["mentioned_member_ids"] == ["m_code"]
    assert lead_routing.routes_through_lead(addressed, room, (addressed,)) is False
    assert lead_routing.routes_through_lead(unaddressed, room, (unaddressed,)) is True


PICK_ROOM = (_member("m_code", "code"), _member("m_rev", "reviewer", "Code Review"),
             _member("m_lead", "lead", "All Hands"), _member("m_cc", "ccbot", "Code"), _member("m_b", "builder", "빌더"))


@pytest.mark.parametrize("member", PICK_ROOM, ids=lambda member: member.handle)
@pytest.mark.parametrize("suffix", [" review this", " Review 부탁", " hands now", "가 확인", ", check", " @code-review"])
def test_a_picked_handle_reaches_its_member_whatever_follows(member, suffix):
    # The composer inserts `@handle ` for a picked Bot: no title or text typed after it moves it.
    # (`@code: check` reads the token `code:` in main too, so that one addresses nobody by design.)
    addressed = _ids(f"@{member.handle}{suffix}", PICK_ROOM)
    assert member.member_id in addressed
    assert set(addressed) <= {member.member_id, "m_rev"}


def test_title_spans_are_recorded_as_code_points_of_the_logged_text():
    members = (_member("m_rev", "reviewer", "Code Review"), _member("m_b", "builder"))
    assert discussion.mention_fields("😀 @code-review 확인", members) == {
        "mentioned_member_ids": ["m_rev"], "mention_spans": [[2, 14, "m_rev"]]}
    # Its @handle already addresses that Bot: nothing to record, the log stays main's.
    assert discussion.mention_fields("😀 @code-review @reviewer", members) == {}


def test_recorded_spans_are_validated_against_the_logged_text():
    room = discussion.DiscussionRoom("r1", "Team", CODE_MEMBERS, "gw-1", 1)
    payload = {"text": "@code-master 확인", "thread_id": "t1", "mentioned_member_ids": ["m_code"],
               "mention_spans": [[0, 12, "m_code"]]}
    raw = {"room_id": "r1", "seq": 1, "event_id": "u1", "kind": "message.user",
           "actor": {"kind": "user", "id": "desktop"}, "payload": payload}
    assert discussion._validate_event(raw, room=room, previous_seq=0).payload["mention_spans"] == [[0, 12, "m_code"]]
    for spans in ([[0, 99, "m_code"]], [[0, 12, "m_res"]], [[3, 2, "m_code"]], "0-12"):
        with pytest.raises(discussion.DiscussionValidationError):
            discussion._validate_event({**raw, "payload": {**payload, "mention_spans": spans}}, room=room, previous_seq=0)
    # Bounds are checked against the stripped text, not trailing whitespace.
    with pytest.raises(discussion.DiscussionValidationError):
        discussion._validate_event(
            {**raw, "payload": {**payload, "text": "@code-master   ", "mention_spans": [[0, 15, "m_code"]]}},
            room=room, previous_seq=0)


# -- a real room on a temp HERMES_HOME ------------------------------------------------------------------


@pytest.fixture
def live(tmp_path, monkeypatch):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _title(home, "coder", "Coder Bot")
    _write_profile(home, "reviewer", {"display_name": "Reviewer"})
    store = open_persistence(profile_scope(home=home))
    service = HostedRoomService(None, store=store, placement="profile")
    service.create_room(room_id=ROOM_ID, name="Core", members=[
        {"member_id": "coder", "profile": "coder", "handle": "coder", "display_name": "Coder Bot",
         "target": {"kind": "local", "profile": "coder"}},
        {"member_id": "reviewer", "profile": "reviewer", "handle": "reviewer", "display_name": "Reviewer",
         "target": {"kind": "local", "profile": "reviewer"}},
        {"member_id": "remote-coder", "profile": "coder", "handle": "coder-remote",
         "display_name": "Remote Coder · Mini", "target": PEER},
    ])
    try:
        yield home, store, service
    finally:
        store.close()


def _log(service: HostedRoomService) -> list[dict]:
    return hosted_rooms.read_events(
        service.store, placement="profile", room_id=ROOM_ID, since_seq=0, limit=hosted_rooms.MAX_LOG_LIMIT)["events"]


def _plan(service: HostedRoomService, routing: str = "everyone") -> discussion.DiscussionDecision:
    room = service._room(ROOM_ID)
    return discussion.plan_next_task(
        room, _log(service), local_profiles=service.room_profiles(room),
        room_context={"routing": routing, "lead_member_id": "reviewer" if routing == "lead" else ""})


def test_a_renamed_bot_answers_to_its_new_title_and_the_peer_does_not(live):
    home, _store, service = live
    _title(home, "coder", "Builder")
    event = service.send(room_id=ROOM_ID, event_id="user-1", payload={"text": "@builder 이 버그 고쳐줘", "thread_id": "t1"})
    assert event["payload"]["mentioned_member_ids"] == ["coder"]
    decision = _plan(service)
    assert decision.status == "task" and decision.task.member.member_id == "coder"


@pytest.mark.parametrize("routing", ["everyone", "lead", "auto"])
def test_rename_mid_discussion_replays_the_same_plan(live, routing):
    home, _store, service = live
    service.send(room_id=ROOM_ID, event_id="user-1", payload={"text": "@coder-bot 이 버그 고쳐줘", "thread_id": "t1"})
    before = _plan(service, routing)
    assert before.status == "task" and before.task.member.member_id == "coder"

    # The coder Bot is renamed and the reviewer takes its old title while the turn is in flight.
    _title(home, "coder", "Builder")
    _title(home, "reviewer", "Coder Bot")
    after = _plan(service, routing)
    assert (after.status, after.reason) == (before.status, before.reason)
    assert after.task.identity == before.task.identity

    # Publication still knows the coder was addressed directly: a silent reply is a failure, not a pass.
    room = service._room(ROOM_ID)
    publication = discussion.plan_publication(
        room, _log(service), after.task, status="settled", result={"text": "(pass)"},
        local_profiles=service.room_profiles(room), mention_members=service._live_members(room))
    assert publication.terminal_kind == "turn.failed"


def test_a_reply_cites_peers_by_live_title_and_replay_keeps_the_citation(live):
    home, store, service = live
    service.send(room_id=ROOM_ID, event_id="user-1", payload={"text": "@coder 시작해줘", "thread_id": "t1"})
    _write_profile(home, "reviewer", {"display_name": "Design Critic"})
    task = _plan(service).task
    room = service._room(ROOM_ID)
    publication = discussion.plan_publication(
        room, _log(service), task, status="settled", result={"text": "@design-critic 리뷰 부탁해요"},
        local_profiles=service.room_profiles(room), mention_members=service._live_members(room))
    for event in publication.events:
        hosted_rooms.append_event(store, placement="profile", **event.append_kwargs(ROOM_ID))
    reply = next(event for event in _log(service) if event["kind"] == "message.member")
    assert reply["payload"]["mentioned_member_ids"] == ["reviewer"]

    _write_profile(home, "reviewer", {"display_name": "Someone Else"})
    follow_up = _plan(service)
    assert follow_up.status == "task" and follow_up.task.member.member_id == "reviewer"
    # A retried publication repeats the reply it already wrote, mentions included.
    retried = discussion.plan_publication(
        room, _log(service), task, status="settled", result={"text": "@design-critic 리뷰 부탁해요"},
        local_profiles=service.room_profiles(room), mention_members=service._live_members(room))
    message = next(event for event in retried.events if event.kind == "message.member")
    assert message.payload["mentioned_member_ids"] == ["reviewer"]


def test_a_retried_send_after_a_rename_is_still_the_same_event(live):
    home, _store, service = live
    payload = {"text": "@coder-bot 고쳐줘", "thread_id": "t1"}
    first = service.send(room_id=ROOM_ID, event_id="user-1", payload=payload)
    _title(home, "coder", "Builder")
    again = service.send(room_id=ROOM_ID, event_id="user-1", payload=payload)
    assert again["seq"] == first["seq"]
    assert again["payload"]["mentioned_member_ids"] == ["coder"]


def test_a_scheduled_post_records_mentions_by_live_title(live):
    home, store, _service = live
    _title(home, "reviewer", "Daily Checker")
    event = post_scheduled_message(
        store, placement="profile", room_id=ROOM_ID, job_id="daily", job_name="Daily", run_key="run-1",
        text="@daily-checker 오늘 보고서 확인")
    assert event["payload"]["mentioned_member_ids"] == ["reviewer"]


def test_the_log_keeps_main_payloads_unless_a_title_changed_who_is_addressed(live):
    """A gateway without display-name mentions (main, an older replica promoted to owner) validates a user
    payload with ``validate_user_payload`` and rejects any other field. Only a message a title routed may
    carry one, so a rollback leaves every room that never used a title mention running as before."""
    _home, _store, service = live
    texts = ["hello", "@coder 봐줘", "@all 공지", "@coder-bot @coder 봐줘", "someone@coder 확인", "@coder-bot 봐줘"]
    payloads = [service.send(room_id=ROOM_ID, event_id=f"user-{index}", payload={"text": text, "thread_id": f"t{index}"})
                ["payload"] for index, text in enumerate(texts)]
    for payload in payloads[:-1]:
        assert discussion.validate_user_payload(payload) == payload
    assert payloads[-1] == {"text": "@coder-bot 봐줘", "thread_id": "t5", "mentioned_member_ids": ["coder"],
                            "mention_spans": [[0, 10, "coder"]]}


def test_a_reply_without_a_title_mention_keeps_mains_member_fields(live):
    _home, _store, service = live
    service.send(room_id=ROOM_ID, event_id="user-1", payload={"text": "@coder 시작해줘", "thread_id": "t1"})
    task = _plan(service).task
    room = service._room(ROOM_ID)
    for text in ("@reviewer 확인 부탁해요", "As @coder-bot I think so"):
        publication = discussion.plan_publication(
            room, _log(service), task, status="settled", result={"text": text},
            local_profiles=service.room_profiles(room), mention_members=service._live_members(room))
        message = next(event for event in publication.events if event.kind == "message.member")
        assert not discussion.RECORDED_MENTION_FIELDS & set(message.payload)


@pytest.mark.parametrize("routing", ["everyone", "lead", "auto"])
@pytest.mark.parametrize("prefix", ["@all ", "@coder-remote ", ""], ids=["broadcast", "handle", "alias-only"])
def test_shared_title_send_keeps_main_routing(live, routing, prefix):
    home, store, service = live
    _title(home, "reviewer", "Coder Bot")
    payload = {"text": f"{prefix}@coder-bot please review", "thread_id": "t1"}
    sent = service.send(room_id=ROOM_ID, event_id="user-1", payload=payload)
    assert sent["payload"] == payload
    assert [event["event_id"] for event in _log(service) if event["kind"] == "message.user"] == ["user-1"]

    plan = _plan(service, routing)
    if not prefix and routing == "lead":
        assert (plan.status, plan.reason) == ("task", "lead_routing")
        assert plan.task.member.member_id == "reviewer"
        assert lead_routing.is_routing_task(plan.task)
    elif not prefix and routing == "auto":
        assert (plan.status, plan.reason, plan.task) == ("route", "router_pending", None)
    else:
        room = service._room(ROOM_ID)
        expected = ["remote-coder"] if prefix == "@coder-remote " else ["coder", "reviewer", "remote-coder"]
        for member_id in expected:
            assert (plan.status, plan.reason) == ("task", "member_turn")
            assert plan.task.member.member_id == member_id
            publication = discussion.plan_publication(
                room, _log(service), plan.task, status="settled", result={"text": "Reviewed."},
                local_profiles=service.room_profiles(room))
            for event in publication.events:
                hosted_rooms.append_event(store, placement="profile", **event.append_kwargs(ROOM_ID))
            plan = _plan(service, routing)
        assert plan.status == "settled"


def test_profile_aliases_coexist_with_live_title_mentions():
    """Frozen profile aliases (HADESK-640: @hermes, @default, @<profile>) keep working without
    recorded fields, combine with live title mentions, and cannot be stolen by another Bot's title."""
    roster = discussion.validate_roster(
        [
            {"member_id": "m-default", "profile": "default", "handle": "spark", "display_name": "Ops Helper"},
            {"member_id": "m-research", "profile": "research", "handle": "research-bot", "display_name": "Spark Ops"},
        ],
        local_profiles=("default", "research"),
    )
    room = discussion.DiscussionRoom("r-alias", "Ops", roster, "gw-1", 1)

    for text in ("@hermes check", "@default check", "@research check"):
        assert discussion.mention_fields(text, roster) == {}
        payload = {"text": text, "thread_id": "t1"}
        expected = ["m-research"] if text.startswith("@research") else ["m-default"]
        assert [m.member_id for m in discussion.addressed_members(payload, roster, default_all=False)] == expected
        assert not lead_routing.routes_through_lead(_user_event(payload), room, ())

    title_payload = {"text": "@ops-helper check", "thread_id": "t2",
                     **discussion.mention_fields("@ops-helper check", roster)}
    assert title_payload["mentioned_member_ids"] == ["m-default"]
    assert not lead_routing.routes_through_lead(_user_event(title_payload), room, ())

    combined = discussion.mention_fields("@hermes and @spark-ops check", roster)
    assert combined["mentioned_member_ids"] == ["m-default", "m-research"]
    assert combined["mention_spans"] == [[12, 22, "m-research"]]

    # A live title matching another local member's profile alias never steals that alias.
    renamed = discussion.validate_roster(
        [
            {"member_id": "m-default", "profile": "default", "handle": "spark", "display_name": "Research"},
            {"member_id": "m-research", "profile": "research", "handle": "research-bot", "display_name": "Analyst"},
        ],
        local_profiles=("default", "research"),
    )
    assert discussion.mention_fields("@research check", renamed) == {}
    assert _ids("@research check", renamed) == ["m-research"]
