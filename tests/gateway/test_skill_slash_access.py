"""Skill and bundle slash commands follow the admin/user slash policy.

Under ``allow_admin_from`` a non-admin runs only what ``user_allowed_commands`` names. ``/<skill>``
and ``/<bundle>`` are never in the command registry, so the registry gate does not see them: the
skill dispatch itself must refuse them. Real ``GatewayRunner._handle_message`` over real skills and
a real bundle on disk; only the turn admission is a stand-in that records what would run. The mid-turn
and ``/loop`` rows drive the real Discord adapter and session authority, with a stand-in turn body.
"""

import asyncio
import json
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionEntry, SessionSource, build_session_key
from tests.gateway import test_messaging_slash_command_fifo as fifo
from tests.waiting import async_wait_until

ADMIN, MEMBER = "111", "999"


def _source(user_id: str) -> SessionSource:
    return SessionSource(platform=Platform.TELEGRAM, user_id=user_id, chat_id="c1", user_name="tester", chat_type="dm")


def _runner(extra: dict):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***", extra=extra)})
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), emit_collect=AsyncMock(return_value=[]), loaded_hooks=False)
    entry = SessionEntry(
        session_key=build_session_key(_source(MEMBER)), session_id="sess-1", created_at=datetime.now(),
        updated_at=datetime.now(), platform=Platform.TELEGRAM, chat_type="dm")
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._session_db = None
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._session_key_for_source = GatewayRunner._session_key_for_source.__get__(runner, GatewayRunner)
    runner.admitted = []

    async def admit(event, source, session_key, stop_epoch):
        runner.admitted.append(event.text)
        return True, "ADMITTED"

    runner._admit_command_turn = admit
    return runner


@pytest.fixture
def skills(tmp_path, monkeypatch):
    skills_dir = tmp_path / "skills"
    for name in ("open-skill", "admin-skill", "combo", "two-part-skill"):
        (skills_dir / name).mkdir(parents=True)
        (skills_dir / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: desc {name}\n---\n\n# {name}\n\nBODY-OF-{name}\n")
    bundles_dir = tmp_path / "skill-bundles"
    bundles_dir.mkdir()
    (bundles_dir / "admin-bundle.yaml").write_text("name: admin-bundle\nskills:\n  - admin-skill\n")
    (bundles_dir / "combo.yaml").write_text("name: combo\nskills:\n  - removed-skill\n")  # loads nothing
    from agent import skill_bundles as bundles, skill_commands
    from tools import skills_tool

    monkeypatch.setattr(skills_tool, "SKILLS_DIR", skills_dir)
    monkeypatch.setenv("HERMES_BUNDLES_DIR", str(bundles_dir))
    monkeypatch.setattr(skill_commands, "_skill_commands_by_key", {})
    monkeypatch.setattr(bundles, "_bundles_cache", {})


async def _send(extra: dict, user_id: str, text: str, quick_commands=None):
    runner = _runner(extra)
    runner.config.quick_commands = quick_commands or {}
    reply = await runner._handle_message(MessageEvent(text=text, source=_source(user_id), message_id="m1"))
    return reply, " ".join(runner.admitted)


GATED = {"allow_admin_from": [ADMIN], "user_allowed_commands": ["status", "open-skill"]}


@pytest.mark.parametrize("text", [
    "/admin-skill do it", "/admin_skill do it", "/open-skill /admin-skill do it", "/admin-bundle do it",
], ids=["skill", "skill-underscore-form", "stacked-behind-an-allowed-skill", "bundle"])
@pytest.mark.asyncio
async def test_non_admin_cannot_load_an_unlisted_skill_or_bundle(skills, text):
    reply, admitted = await _send(GATED, MEMBER, text)
    assert "admin-only" in reply and "ADMITTED" not in reply
    assert "BODY-OF-admin-skill" not in admitted


@pytest.mark.parametrize(("extra", "user_id", "text", "loaded"), [
    (GATED, MEMBER, "/open-skill do it", ["open-skill"]),
    ({**GATED, "user_allowed_commands": ["open_skill"]}, MEMBER, "/open-skill do it", ["open-skill"]),
    ({**GATED, "user_allowed_commands": ["two-part_skill"]}, MEMBER, "/two_part-skill do it", ["two-part-skill"]),
    ({**GATED, "user_allowed_commands": ["admin-bundle"]}, MEMBER, "/admin-bundle do it", ["admin-skill"]),
    (GATED, ADMIN, "/open-skill /admin-skill do it", ["open-skill", "admin-skill"]),
    (GATED, ADMIN, "/admin-bundle do it", ["admin-skill"]),
    ({}, MEMBER, "/admin-skill do it", ["admin-skill"]),
], ids=["listed-skill", "listed-in-underscore-form", "listed-in-mixed-form", "listed-bundle", "admin-stacked", "admin-bundle", "no-admin-list"])
@pytest.mark.asyncio
async def test_listed_skills_admins_and_ungated_scopes_still_load(skills, extra, user_id, text, loaded):
    reply, admitted = await _send(extra, user_id, text)
    assert reply == "ADMITTED"
    assert all(f"BODY-OF-{name}" in admitted for name in loaded)


@pytest.mark.parametrize(("extra", "chat_type", "loads"), [
    ({}, "dm", True), ({}, "group", True), ({}, "", True), ({"user_allowed_commands": ["status"]}, "dm", True),
    (GATED, "dm", False), ({"group_allow_admin_from": []}, "group", False), ({"group_allow_admin_from": [ADMIN]}, "", False),
], ids=["dm", "group", "unknown-type", "commands-list-only", "admin-list", "empty-admin-list", "one-scope-gated"])
@pytest.mark.asyncio
async def test_a_bot_needs_a_skill_listed_only_where_an_admin_list_is_set(skills, extra, chat_type, loads):
    """Without one, skills, bundles and ``/loop resume`` stay open to bots, unlike built-in commands."""
    source = _source(MEMBER)
    source.is_bot, source.chat_type = True, chat_type
    for text in ("/admin-skill do it", "/admin-bundle do it"):
        runner = _runner(extra)
        reply = await runner._handle_message(MessageEvent(text=text, source=source, message_id="m1"))
        assert ("BODY-OF-admin-skill" in " ".join(runner.admitted)) is loads
        assert ("admin-only" in reply) is not loads
    others_loop = SimpleNamespace(status="paused", prompt="/admin-skill do it", route={"user_id": ADMIN})
    assert (runner._loop_resume_denied(source, others_loop) is None) is loads
    assert "admin-only" in await runner._handle_message(MessageEvent(text="/new", source=source, message_id="m2"))


@pytest.mark.asyncio
async def test_an_empty_bundle_does_not_open_the_skills_stacked_behind_its_name(skills):
    """A bundle that loads nothing falls through to the skill of the same name, stacked skills included."""
    reply, admitted = await _send({**GATED, "user_allowed_commands": ["combo"]}, MEMBER, "/combo /admin-skill do it")
    assert "/admin-skill is admin-only" in reply and not admitted


@pytest.mark.asyncio
async def test_an_alias_to_a_skill_needs_the_skill_listed(skills):
    alias = {"al": {"type": "alias", "target": "/admin-skill"}}
    reply, admitted = await _send({**GATED, "user_allowed_commands": ["al"]}, MEMBER, "/al do it", alias)
    assert "/admin-skill is admin-only" in reply and not admitted


@pytest.mark.asyncio
async def test_an_unreadable_bundle_file_does_not_break_a_listed_skill(skills, tmp_path):
    (tmp_path / "skill-bundles" / "bad.yaml").write_bytes(b"name: caf\xe9\nskills:\n  - open-skill\n")
    reply, admitted = await _send(GATED, MEMBER, "/open-skill do it")
    assert reply == "ADMITTED" and "BODY-OF-open-skill" in admitted


FOLDED = {"goal-add": "subgoal", "model-runtime": "codex-runtime", "status-egress": "egress", "help-pages": "commands"}


@pytest.mark.parametrize("name", [*FOLDED, "goal-add-bundle"])
@pytest.mark.asyncio
async def test_a_retired_command_in_the_list_opens_no_skill_or_bundle(skills, tmp_path, name):
    """``subgoal`` in the list grants the ``goal-add`` permission key, not a skill that carries that name."""
    slug = name.removesuffix("-bundle")
    if name == slug:
        (tmp_path / "skills" / slug).mkdir()
        (tmp_path / "skills" / slug / "SKILL.md").write_text(f"---\nname: {slug}\ndescription: d\n---\n\nBODY-OF-{slug}\n")
    else:
        (tmp_path / "skill-bundles" / f"{slug}.yaml").write_text(f"name: {slug}\nskills:\n  - admin-skill\n")
    for listed, loads in ((FOLDED[slug], False), (slug, True)):
        reply, admitted = await _send({**GATED, "user_allowed_commands": [listed]}, MEMBER, f"/{slug} do it")
        assert ("BODY-OF-" in admitted) is loads
        assert (f"/{slug} is admin-only" in reply) is not loads


def test_a_chat_of_unknown_type_lists_only_the_names_both_scopes_list():
    from gateway.slash_access import policy_for_chat_type

    policy = policy_for_chat_type({
        "allow_admin_from": [ADMIN], "user_allowed_commands": ["a_skill", "b"],
        "group_allow_admin_from": [ADMIN], "group_user_allowed_commands": ["/A-skill", "c"]}, "")
    assert policy.listed_names == {"a-skill"}


def _discord(extra: dict) -> dict:
    return {Platform.DISCORD: PlatformConfig(enabled=True, token="***", extra=extra)}


@pytest.mark.usefixtures("authority_cwd_in_tmp")
@pytest.mark.parametrize(("text", "queued"), [("/admin-skill do it", False), ("/open-skill do it", True)])
@pytest.mark.asyncio
async def test_the_same_rule_holds_while_a_turn_runs(skills, monkeypatch, text, queued):
    rig = await fifo._start_a(monkeypatch, "queue")
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42,999")
    rig.runner.config.platforms = _discord({"allow_admin_from": ["42"], "user_allowed_commands": ["open-skill"]})
    source = rig.adapter.build_source(chat_id="42", chat_type="dm", user_id=MEMBER)
    await rig.adapter.handle_message(
        MessageEvent(text=text, message_type=MessageType.COMMAND, source=source, message_id="C"))
    await async_wait_until(lambda: rig.sent or len(fifo._rows(rig)) == 2, what="the command's outcome")
    rows, sent = fifo._rows(rig), list(rig.sent)
    rig.finish.set()
    await async_wait_until(lambda: not queued or ("C", True) in rig.order, timeout=15, what="the queued turn")
    assert len(rows) == (2 if queued else 1)
    assert any("admin-only" in reply for reply in sent) is not queued


async def _thread(monkeypatch):
    """A gated Discord thread two members share: ``say`` sends as a member, ``tick`` fires the due loop."""
    from gateway.session_authority import initialize_session_authority
    from hermes_cli.goals import manager as goals
    from hermes_cli.loops import LoopManager

    goals._DB_CACHE.clear()
    await asyncio.to_thread(goals._get_session_db)  # a cold store may drop a loop set on the event loop
    runner, adapter, sent = fifo._owner(monkeypatch, "queue")
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42,999")
    await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    runner.config.platforms = _discord({
        "group_allow_admin_from": ["42"], "group_user_allowed_commands": ["loop"], "allow_admin_from": [MEMBER]})
    turns, chats = [], []

    async def turn(event, source, quick_key, run_generation):
        turns.append(event.text)
        chats.append(source.chat_id)
        return "ok"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)

    async def say(user_id, text):
        source = adapter.build_source(chat_id="t1", chat_type="thread", thread_id="t1", user_id=user_id)
        turns.clear()
        sent.clear()
        await adapter.handle_message(MessageEvent(text=text, source=source, message_id=f"{user_id}:{text}"))
        key = runner._session_key_for_source(source)
        await async_wait_until(lambda: (turns or sent) and key not in runner._running_agents
                               and key not in adapter._active_sessions, what=f"the outcome of {text}")
        return runner.session_store.peek_session_id(key)

    async def tick(sid, scanned=None):
        turns.clear()
        sent.clear()
        state = scanned or LoopManager(session_id=sid).state
        await runner._loop_wakeup_fire_one(sid, state, time.time() + 120, set())
        await async_wait_until(lambda: turns or sent or LoopManager(session_id=sid).is_due(), what="the tick's outcome")

    return SimpleNamespace(say=say, tick=tick, turns=turns, sent=sent, loop=lambda sid: LoopManager(session_id=sid),
                           runner=runner, adapter=adapter, chats=chats)


@pytest.mark.usefixtures("authority_cwd_in_tmp")
@pytest.mark.parametrize(("opener", "setter", "loads"), [
    (MEMBER, "42", True), ("42", MEMBER, False), (MEMBER, None, True),
], ids=["admin-loop-in-a-members-thread", "member-loop-in-an-admins-thread", "loop-set-in-the-cli"])
@pytest.mark.asyncio
async def test_a_loop_tick_is_judged_by_who_set_the_loop(skills, monkeypatch, opener, setter, loads):
    """The tick runs under the shared thread's saved source, whose user is whoever opened the thread."""
    rig = await _thread(monkeypatch)
    sid = await rig.say(opener, "hi")
    if setter is None:
        rig.loop(sid).set("/admin-skill do it", interval_seconds=60)
    else:
        await rig.say(setter, "/loop 1m /admin-skill do it")
    await rig.tick(sid)

    assert any("BODY-OF-admin-skill" in text for text in rig.turns) is loads
    assert any("/admin-skill is admin-only" in reply for reply in rig.sent) is not loads


@pytest.mark.usefixtures("authority_cwd_in_tmp")
@pytest.mark.parametrize(("before", "after", "loads"), [
    ("42", MEMBER, False), (None, MEMBER, False), (MEMBER, "42", True), (MEMBER, None, True),
], ids=["admin-to-member", "cli-to-member", "member-to-admin", "member-to-cli"])
@pytest.mark.asyncio
async def test_a_loop_replaced_during_the_scan_is_judged_by_its_new_setter(skills, monkeypatch, before, after, loads):
    """The watcher reads every due loop, then fires them one by one: a loop may be replaced in between."""
    rig = await _thread(monkeypatch)
    sid = await rig.say("42", "hi")

    async def set_loop(setter, prompt):
        if setter is None:
            rig.loop(sid).set(prompt, interval_seconds=60)
        else:
            await rig.say(setter, f"/loop 1m {prompt}")

    await set_loop(before, "/open-skill do it")
    scanned = rig.loop(sid).state
    await set_loop(after, "/admin-skill do it")
    await rig.tick(sid, scanned)
    if not (rig.turns or rig.sent):  # replaced by somebody else: the next scan runs it
        await rig.tick(sid)

    assert any("BODY-OF-admin-skill" in text for text in rig.turns) is loads
    assert any("/admin-skill is admin-only" in reply for reply in rig.sent) is not loads


@pytest.mark.usefixtures("authority_cwd_in_tmp")
@pytest.mark.parametrize(("setter", "loads"), [(MEMBER, True), ("42", False)])
@pytest.mark.asyncio
async def test_a_loop_replaced_from_another_chat_runs_in_that_chat(skills, monkeypatch, setter, loads):
    """``/resume`` opens one session in two chats: the DM's loop follows the DM's admin list and answers there."""
    rig = await _thread(monkeypatch)
    sid = await rig.say("42", "hi")
    await rig.say("42", "/loop 1m /open-skill do it")
    scanned = rig.loop(sid).state
    rig.loop(sid).set("/admin-skill do it", interval_seconds=60, route={
        "platform": "discord", "chat_id": "dm-B", "chat_type": "dm", "user_id": setter})
    replies = []

    async def send(chat_id, content, **_kwargs):
        replies.append((chat_id, content))
        return SendResult(success=True, message_id="s")

    monkeypatch.setattr(rig.adapter, "send", send)
    rig.chats.clear()
    await rig.tick(sid, scanned)
    state = rig.loop(sid).state
    assert not (rig.turns or replies) and (state.ticks_fired, state.awaiting_response) == (0, False)

    await rig.runner._loop_wakeup_fire_one(sid, state, time.time(), set())  # due at once, not an interval later
    await async_wait_until(lambda: rig.turns or replies, what="the tick's outcome")
    assert any("BODY-OF-admin-skill" in text for text in rig.turns) is loads
    assert any("/admin-skill is admin-only" in text for _chat, text in replies) is not loads
    assert {*rig.chats, *(chat for chat, _text in replies)} == {"dm-B"}


@pytest.mark.usefixtures("authority_cwd_in_tmp")
@pytest.mark.parametrize(("opener", "setter", "loads"), [
    ("42", "42", True), (MEMBER, None, True), ("42", MEMBER, False),
], ids=["admins-loop", "loop-set-in-the-cli", "refused-loop"])
@pytest.mark.asyncio
async def test_a_message_behind_a_waiting_loop_tick_runs_on_its_own(skills, monkeypatch, opener, setter, loads):
    """The last reply is still being sent, so the tick waits in the adapter's slot when a member writes."""
    rig = await _thread(monkeypatch)
    adapter = rig.adapter
    adapter._busy_text_mode = rig.runner._busy_text_mode = "queue"
    sid = await rig.say(opener, "hi")
    if setter is None:
        rig.loop(sid).set("/admin-skill do it", interval_seconds=60)
    else:
        await rig.say(setter, "/loop 1m /admin-skill do it")
    source = adapter.build_source(chat_id="t1", chat_type="thread", thread_id="t1", user_id=MEMBER)
    key, sending, deliver = rig.runner._session_key_for_source(source), asyncio.Event(), asyncio.Event()

    async def send(chat_id, content, **_kwargs):
        sending.set()
        await deliver.wait()
        rig.sent.append(content)
        return SendResult(success=True, message_id="s")

    monkeypatch.setattr(adapter, "send", send)
    rig.turns.clear()
    rig.sent.clear()
    await adapter.handle_message(MessageEvent(text="/whoami", source=source, message_id="w"))
    await asyncio.wait_for(sending.wait(), 10)
    await rig.runner._loop_wakeup_fire_one(sid, rig.loop(sid).state, time.time() + 120, set())
    assert adapter._pending_messages[key].internal
    for name in ("notacommand", "another"):
        await adapter.handle_message(MessageEvent(text=f"/{name} extra words", source=source, message_id=name))
    await adapter._flush_text_debounce_now(key)  # the hold window ends while the tick still waits
    deliver.set()

    await async_wait_until(lambda: any("/another" in text for text in rig.sent), timeout=15, what="the last reply")
    assert len([text for text in rig.sent if "/notacommand" in text or "/another" in text]) == 2
    assert not any("extra words" in turn for turn in rig.turns)
    assert any("BODY-OF-admin-skill" in turn for turn in rig.turns) is loads
    assert any("/admin-skill is admin-only" in text for text in rig.sent) is not loads


@pytest.mark.usefixtures("authority_cwd_in_tmp")
@pytest.mark.parametrize(("setter", "prompt", "caller", "resumes"), [
    ("42", "/admin-skill do it", MEMBER, False),
    (None, "/admin-skill do it", MEMBER, False),
    (MEMBER, "/admin-skill do it", "42", True),
    (None, "/admin-skill do it", "42", True),
    (MEMBER, "/admin-skill do it", MEMBER, True),
    ("42", "check the deploy", MEMBER, True),
], ids=["member-on-an-admins", "member-on-one-set-in-the-cli", "admin-on-a-members",
        "admin-on-one-set-in-the-cli", "member-on-their-own", "plain-prompt"])
@pytest.mark.parametrize("stopped", ["paused", "done"])
@pytest.mark.asyncio
async def test_a_slash_loop_is_resumed_only_by_its_setter_or_an_admin(
        skills, monkeypatch, setter, prompt, caller, resumes, stopped):
    rig = await _thread(monkeypatch)
    sid = await rig.say("42", "hi")
    if setter is None:
        rig.loop(sid).set(prompt, interval_seconds=60)
    else:
        await rig.say(setter, f"/loop 1m {prompt}")
    mgr = rig.loop(sid)
    mgr.pause()
    mgr.state.status = stopped
    mgr._save()
    route = mgr.state.route

    await rig.say(caller, "/loop resume")

    state = rig.loop(sid).state
    assert (state.status, state.route) == ("active" if resumes else stopped, route)
    assert any("/loop resume is admin-only" in reply for reply in rig.sent) is not resumes


PHONE, LID = "351912345678@s.whatsapp.net", "77214955630717@lid"


@pytest.mark.parametrize(("setter", "caller", "resumes"), [
    (PHONE, LID, True), (LID, PHONE, True), (PHONE, "88888888888888@lid", False), (PHONE, "351912345678@lid", False),
    (None, LID, False),
], ids=["phone-then-lid", "lid-then-phone", "another-member", "unmapped-lid-with-the-phones-digits", "set-in-the-cli"])
@pytest.mark.asyncio
async def test_a_whatsapp_member_resumes_their_own_loop_under_either_id(skills, monkeypatch, setter, caller, resumes):
    """The bridge names one member by phone or by LID; only its own mapping files tie the two together."""
    from hermes_cli.goals import manager as goals
    from hermes_cli.loops import LoopManager
    from hermes_constants import get_hermes_home

    session_dir = get_hermes_home() / "platforms" / "whatsapp" / "session"
    session_dir.mkdir(parents=True)
    phone, lid = PHONE.partition("@")[0], LID.partition("@")[0]
    (session_dir / f"lid-mapping-{phone}.json").write_text(json.dumps(lid), encoding="utf-8")
    (session_dir / f"lid-mapping-{lid}_reverse.json").write_text(json.dumps(phone), encoding="utf-8")
    goals._DB_CACHE.clear()
    await asyncio.to_thread(goals._get_session_db)  # a cold store may drop a loop set on the event loop
    runner = _runner({})
    runner.adapters = {Platform.WHATSAPP: runner.adapters[Platform.TELEGRAM]}
    runner.config.platforms = {Platform.WHATSAPP: PlatformConfig(enabled=True, extra={
        "group_allow_admin_from": [ADMIN], "group_user_allowed_commands": ["loop", "open-skill"]})}

    async def say(user_id, text):
        source = SessionSource(platform=Platform.WHATSAPP, user_id=user_id, chat_id="g1@g.us", chat_type="group")
        return await runner._handle_message(MessageEvent(text=text, source=source, message_id=text))

    if setter is None:
        LoopManager(session_id="sess-1").set("/open-skill do it", interval_seconds=60)
    else:
        await say(setter, "/loop 1m /open-skill do it")
    LoopManager(session_id="sess-1").pause()

    reply = await say(caller, "/loop resume")

    state = LoopManager(session_id="sess-1").state
    assert (state.status, state.route.get("user_id")) == ("active" if resumes else "paused", setter)
    assert ("/loop resume is admin-only" in reply) is not resumes
