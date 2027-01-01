"""A chat opened with only a link or a screenshot is named once the agent says what it is about."""

import json
import threading
from types import SimpleNamespace

import pytest

from agent.title_generator import (
    apply_subagent_title, note_title_progress, settle_title_from_answer, wait_for_title_upgrades)
from agent.turn_context import _maybe_title_session_at_turn_start, start_deferred_title_upgrade
from persistence.conversation.sessions import TitleSource
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle

LINK = "https://discord.com/channels/1/100200300400500600"
OPENER = (f"investigate this @url:`{LINK}`\n\n--- Attached Context ---\n\n"
          f"@url:`{LINK}` (83 tokens)\nQR code login is now ready")
PROGRESS = "The thread is about restarting the gateway without dropping work."
ANSWER = "The gateway can restart without dropping sessions, and the fix is merged."


def reply(title, needs_context=False):
    return Text(json.dumps({"title": title, "needs_context": needs_context}))


@pytest.fixture
def chat(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "sess-1", "cli")
    seen = []
    agent = SimpleNamespace(
        _session_db=db, persistence=db, session_id="sess-1", platform="cli", _session_db_created=True,
        model="", provider="", base_url="", api_key="", api_mode="",
        _title_followup=None, _on_session_title=lambda title, source: seen.append((title, source)),
        _interim_assistant_visible_text=lambda message: message.get("content") or "",
    )
    messages = []

    def user(text, wait=True):
        messages.append({"role": "user", "content": text})
        _maybe_title_session_at_turn_start(agent, messages)
        if wait:
            wait_for_title_upgrades()

    def progress(text, after_tool=True, wait=True):
        if after_tool:
            messages.append({"role": "tool", "content": "result"})
        messages.append({"role": "assistant", "content": text, "tool_calls": [{"id": "1"}]})
        note_title_progress(agent, messages, messages[-1])
        if wait:
            wait_for_title_upgrades()

    def answer(text, stopped=False, wait=True):
        messages.append({"role": "assistant", "content": text})
        settle_title_from_answer(agent, text, stopped=stopped)
        if wait:
            wait_for_title_upgrades()

    def stored():
        return db.sessions.get_title("sess-1"), db.sessions.get_title_source("sess-1")

    return SimpleNamespace(db=db, agent=agent, user=user, progress=progress, answer=answer, stored=stored, seen=seen)


def test_the_answer_names_a_chat_opened_with_a_link(chat, fake_llm):
    fake_llm.push_aux(reply("Discord thread link", True), reply("Gateway restart without dropping sessions"))
    chat.user(OPENER)
    assert chat.stored() == ("Discord thread link", TitleSource.DERIVED)

    chat.answer(ANSWER)

    assert chat.stored() == ("Gateway restart without dropping sessions", TitleSource.LLM)
    assert [source for _, source in chat.seen].count("llm") == 1
    asked = fake_llm.aux_requests()[-1]["messages"][-1]["content"]
    assert "investigate this" in asked and ANSWER in asked
    assert "QR code login" not in asked


def test_a_greeting_from_the_answer_leaves_the_next_turn_free_to_name_the_chat(chat, fake_llm):
    fake_llm.push_aux(reply("Message link", True), reply("Friendly greeting"), reply("Duplicate listing alerts"))
    chat.user(OPENER)
    chat.answer("The message just says hello.")
    assert chat.stored() == ("Message link", TitleSource.DERIVED)

    chat.user("Why did the same listing alert arrive twice?")
    assert chat.stored() == ("Duplicate listing alerts", TitleSource.LLM)


@pytest.mark.parametrize("first_update", [reply("Discord archive lookup", True), reply("Friendly greeting in chat")])
def test_a_progress_update_names_it_early_and_the_answer_can_still_correct_it(chat, fake_llm, first_update):
    fake_llm.push_aux(reply("Discord thread link", True), first_update,
                      reply("Gateway restart"), reply("Gateway restart without dropping sessions"))
    chat.user(OPENER)
    chat.progress("The link only shows a login page, so I'll use the archive.")
    assert chat.stored() == ("Discord thread link", TitleSource.DERIVED)
    chat.progress(PROGRESS)
    assert chat.stored() == ("Gateway restart", TitleSource.DERIVED)
    chat.progress("Now checking the tickets.")
    assert len(fake_llm.aux_requests()) == 3

    chat.answer(ANSWER)
    assert chat.stored() == ("Gateway restart without dropping sessions", TitleSource.LLM)


def test_progress_updates_stop_asking_after_three_vague_replies(chat, fake_llm):
    fake_llm.set_aux_responder(lambda _request: reply("Discord thread link", True))
    chat.user(OPENER)
    for n in range(6):
        chat.progress(f"Still reading, step {n}.")
    assert len(fake_llm.aux_requests()) == 4


def test_a_clear_opener_is_named_once(chat, fake_llm):
    fake_llm.push_aux(reply("Flaky auth test"))
    chat.user("fix the flaky auth test in login")
    chat.progress(PROGRESS)
    chat.answer(ANSWER)
    assert chat.stored() == ("Flaky auth test", TitleSource.LLM)
    assert len(fake_llm.aux_requests()) == 1


def test_a_name_the_user_typed_meanwhile_stays(chat, fake_llm):
    fake_llm.push_aux(reply("Discord thread link", True))
    chat.user(OPENER)
    chat.db.sessions.set_title("sess-1", "My name")
    chat.progress(PROGRESS)
    chat.answer(ANSWER)
    assert chat.stored() == ("My name", TitleSource.USER)
    assert len(fake_llm.aux_requests()) == 1


def test_a_stopped_turn_leaves_the_name_open_for_the_next_message(chat, fake_llm):
    fake_llm.push_aux(reply("Discord thread link", True), reply("Unclear request", True),
                      reply("Gateway restart without dropping sessions"))
    chat.user(OPENER)
    chat.answer("Operation interrupted.", stopped=True)
    assert chat.stored() == ("Discord thread link", TitleSource.DERIVED)

    chat.user("keep going")
    assert chat.stored() == ("Discord thread link", TitleSource.DERIVED)
    chat.answer(ANSWER)
    assert chat.stored() == ("Gateway restart without dropping sessions", TitleSource.LLM)


def test_progress_a_plugin_is_holding_back_never_reaches_the_title(chat, fake_llm):
    fake_llm.push_aux(reply("Discord thread link", True))
    chat.user(OPENER)
    chat.agent._hold_stream = True
    chat.progress(PROGRESS)
    assert len(fake_llm.aux_requests()) == 1


def test_recalled_memory_and_secrets_in_a_reply_never_reaches_the_title_model(chat, fake_llm):
    fake_llm.push_aux(reply("Discord thread link", True), reply("Gateway restart"))
    chat.user(OPENER)
    signed = "https://files.example/log?access_token=abcdef0123456789abcdef0123456789"
    chat.answer(f"<memory-context>\nprivate diary\n</memory-context>\n\n{ANSWER} See {signed}")
    asked = fake_llm.aux_requests()[-1]["messages"][-1]["content"]
    assert ANSWER in asked and "private diary" not in asked and "abcdef0123456789" not in asked


def test_an_update_that_arrives_while_the_opener_is_being_titled_is_kept(chat, fake_llm):
    asked, release = threading.Event(), threading.Event()

    def titler(request):
        if PROGRESS in request["body"]["messages"][-1]["content"]:
            return reply("Gateway restart")
        asked.set()
        release.wait(20)
        return reply("Discord thread link", True)

    fake_llm.set_aux_responder(titler)
    chat.user(OPENER, wait=False)
    assert asked.wait(20)
    chat.progress(PROGRESS, wait=False)
    release.set()
    wait_for_title_upgrades()
    assert chat.stored() == ("Gateway restart", TitleSource.DERIVED)


def test_a_quick_second_message_does_not_take_the_name_from_the_first_answer(chat, fake_llm):
    """Even on another agent object: the gateway may rebuild a chat's agent between turns."""
    asked, release = threading.Event(), threading.Event()

    def titler(request):
        text = request["body"]["messages"][-1]["content"]
        if ANSWER in text:
            asked.set()
            release.wait(20)
            return reply("Gateway restart without dropping sessions")
        return reply("Discord thread link", True) if LINK in text else reply("Add tests")

    fake_llm.set_aux_responder(titler)
    chat.user(OPENER)
    chat.answer(ANSWER, wait=False)
    assert asked.wait(20)
    _maybe_title_session_at_turn_start(SimpleNamespace(**vars(chat.agent)), [
        {"role": "user", "content": OPENER}, {"role": "assistant", "content": ANSWER},
        {"role": "user", "content": "now add tests for it"}])
    release.set()
    wait_for_title_upgrades()
    assert chat.stored() == ("Gateway restart without dropping sessions", TitleSource.LLM)
    assert len(fake_llm.aux_requests()) == 2


SCREENSHOT = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}


def test_a_bare_screenshot_is_named_from_the_reply(chat, fake_llm):
    fake_llm.push_aux(reply("Garbled sidebar text"), reply("Sidebar text garbled after resume"))
    chat.user([SCREENSHOT])
    assert chat.stored()[0] is None and not fake_llm.aux_requests()

    chat.progress("The screenshot shows garbled sidebar text.", after_tool=False)
    assert chat.stored() == ("Garbled sidebar text", TitleSource.DERIVED)
    chat.answer("The sidebar text is garbled after resume.")
    assert chat.stored() == ("Sidebar text garbled after resume", TitleSource.LLM)


def test_a_screenshot_sent_from_the_app_is_named_from_the_first_look(chat, fake_llm):
    """The apps add a default caption to a bare screenshot, so it is titled like any opener that names no topic."""
    fake_llm.push_aux(reply("Image content description", True), reply("Garbled sidebar text"))
    chat.user([{"type": "text", "text": "What do you see in this image?\n\n[Image attached at: /tmp/a.png]"}, SCREENSHOT])
    chat.progress("The screenshot shows garbled sidebar text.", after_tool=False)
    assert chat.stored() == ("Garbled sidebar text", TitleSource.DERIVED)


CLIP = {"type": "input_audio", "input_audio": {"data": "AA==", "format": "mp3"}}


@pytest.mark.parametrize("content", [
    [{"type": "text", "text": "fix\n\n[Image attached at: /home/me/shot.png]"}, SCREENSHOT],
    [{"type": "text", "text": "fix\n\n[Video attached at: /home/me/clip.mp4 | 0m12s]"},
     {"type": "text", "text": "[Video frames from /home/me/clip.mp4 | 12 frames in order, 1 per second]"}, SCREENSHOT],
    [{"type": "text", "text": "fix\n\n[Audio attached at: C:\\Users\\me\\rec.mp3 | 0m40s]"}, CLIP],
], ids=["image", "video", "audio"])
def test_fix_with_a_file_is_named_from_the_first_look_and_keeps_its_folder_private(chat, fake_llm, content):
    fake_llm.push_aux(reply("Fix attached file", True), reply("Garbled sidebar text"))
    chat.user(content)
    chat.progress("It shows garbled sidebar text.", after_tool=False)
    assert chat.stored() == ("Garbled sidebar text", TitleSource.DERIVED)
    for request in fake_llm.aux_requests():
        asked = request["messages"][-1]["content"]
        assert "fix" in asked and " attached at: " in asked
        assert "/home/me" not in asked and "Users" not in asked


@pytest.mark.parametrize("note", [
    "[The user attached an image: shot.png]\n[Examine it with the vision_analyze tool using image_url: /home/me/shot.png]",
    "[The user attached a video at: /home/me/clip.mp4]",
    "[The user attached an audio file at: /home/me/rec.mp3]",
    "[User sent audio: /home/me/rec.ogg]",
    "[The user sent a voice message: /home/me/rec.ogg (duration: 0:12)]",
    "[Shared attachment] file: /home/me/a.pdf",
    "[The user sent a video attachment: 'clip.mp4'. It is saved at: /home/me/clip.mp4. Its content is not inlined here.]",
    "[The user sent an image~ Here's what I can see:\na bar]\n[If you need a closer look, use vision_analyze with "
    "image_url: /home/me/shot.png ~]",
])
def test_a_file_the_model_cannot_open_directly_is_named_after_a_tool_without_its_folder(chat, fake_llm, note):
    fake_llm.push_aux(reply("Fix attached file", True), reply("Garbled sidebar text"))
    chat.user(f"{note}\n\nfix")
    chat.progress("It shows garbled sidebar text.")
    assert chat.stored() == ("Garbled sidebar text", TitleSource.DERIVED)
    for request in fake_llm.aux_requests():
        asked = request["messages"][-1]["content"]
        assert "/home/me" not in asked and note.rsplit("/home/me/")[-1] in asked


def test_a_bare_recording_is_named_from_the_reply(chat, fake_llm):
    fake_llm.push_aux(reply("Standup recording summary"))
    chat.user([CLIP])
    chat.answer("The recording is Monday's standup.")
    assert chat.stored() == ("Standup recording summary", TitleSource.LLM)


@pytest.mark.parametrize("rejected", ["Code changes", "Friendly greeting", "I cannot open that link, " + "so please tell me " * 4])
def test_a_flagged_opener_is_renamed_even_when_its_own_title_is_rejected(chat, fake_llm, rejected):
    fake_llm.push_aux(reply(rejected, True), reply("Gateway restart"))
    chat.user(OPENER)
    chat.answer(ANSWER)
    assert chat.stored() == ("Gateway restart", TitleSource.LLM)


def test_a_name_another_chat_holds_keeps_its_number_when_the_answer_repeats_it(chat, fake_llm):
    seed_session(chat.db, "other", "cli")
    chat.db.sessions.set_title("other", "Gateway restart")
    fake_llm.push_aux(reply("Discord thread link", True), reply("Gateway restart"), reply("Gateway restart"))
    chat.user(OPENER)
    chat.progress(PROGRESS)
    assert chat.stored() == ("Gateway restart #2", TitleSource.DERIVED)
    chat.answer(ANSWER)
    assert chat.stored() == ("Gateway restart #2", TitleSource.LLM)


def test_a_number_that_belongs_to_an_early_title_is_not_kept(chat, fake_llm):
    fake_llm.push_aux(reply("Discord thread link", True), reply("Gateway restart #42"), reply("Gateway restart"))
    chat.user(OPENER)
    chat.progress(PROGRESS)
    chat.answer(ANSWER)
    assert chat.stored() == ("Gateway restart", TitleSource.LLM)


def test_a_draft_in_the_reply_does_not_override_its_final_title(chat, fake_llm):
    draft = json.dumps({"title": "Discord thread", "needs_context": False})
    fake_llm.push_aux(Text(f"<think>{draft}</think>\n" + reply("Discord thread link", True).text), reply("Gateway restart"))
    chat.user(OPENER)
    assert chat.stored() == ("Discord thread link", TitleSource.DERIVED)
    chat.answer(ANSWER)
    assert chat.stored() == ("Gateway restart", TitleSource.LLM)


def test_a_turn_that_failed_over_to_another_model_still_names_the_chat(chat, fake_llm):
    fake_llm.push_aux(reply("Discord thread link", True), reply("Gateway restart"))
    chat.user(OPENER)
    chat.agent.model = "fallback-model"
    chat.answer(ANSWER)
    assert chat.stored() == ("Gateway restart", TitleSource.LLM)


def test_a_held_back_title_request_follows_a_failover_too(chat, fake_llm):
    fake_llm.push_aux(reply("Discord thread link", True), reply("Gateway restart"))
    chat.agent.provider = "custom"  # the title shares the chat's own local server
    chat.user(OPENER)
    assert not fake_llm.aux_requests()
    chat.agent.model, chat.agent.provider = "fallback-model", ""
    start_deferred_title_upgrade(chat.agent)
    wait_for_title_upgrades()
    assert chat.stored() == ("Discord thread link", TitleSource.DERIVED)
    chat.answer(ANSWER)
    assert chat.stored() == ("Gateway restart", TitleSource.LLM)


def test_two_quick_screenshots_are_named_after_the_first(chat, fake_llm):
    asked, release = threading.Event(), threading.Event()

    def titler(request):
        if "first answer" in request["body"]["messages"][-1]["content"]:
            asked.set()
            release.wait(20)
            return reply("First screenshot topic")
        return reply("Second screenshot topic")

    fake_llm.set_aux_responder(titler)
    chat.user([SCREENSHOT])
    chat.answer("The first answer.", wait=False)
    assert asked.wait(20)
    chat.user([SCREENSHOT], wait=False)
    chat.answer("The second one.", wait=False)
    release.set()
    wait_for_title_upgrades()
    assert chat.stored() == ("First screenshot topic", TitleSource.LLM)
    assert len(fake_llm.aux_requests()) == 1


def test_a_bare_attachment_is_named_without_sending_its_path(chat, fake_llm):
    fake_llm.push_aux(reply("Quarterly budget review"))
    chat.user("@file:`/home/me/private/budget.xlsx`")
    chat.progress("The budget is over by ten percent.", after_tool=False)
    assert chat.stored() == ("Quarterly budget review", TitleSource.DERIVED)
    assert "/home/me" not in fake_llm.aux_requests()[-1]["messages"][-1]["content"]


@pytest.mark.parametrize("in_reasoning", [False, True])
def test_a_flagged_opener_without_a_title_is_still_named_later(chat, fake_llm, in_reasoning):
    flagged = reply("", True)
    fake_llm.push_aux(Text("", reasoning=flagged.text) if in_reasoning else flagged, reply("Gateway restart"))
    chat.user(OPENER)
    chat.answer(ANSWER)
    assert chat.stored() == ("Gateway restart", TitleSource.LLM)


def test_a_screenshot_sent_later_does_not_rename_the_chat(chat, fake_llm):
    fake_llm.push_aux(reply("Discord thread link", True))
    chat.user(OPENER)
    chat.user([SCREENSHOT])
    chat.answer("The sidebar text is garbled.")
    assert chat.stored() == ("Discord thread link", TitleSource.DERIVED)


def test_a_plan_before_the_first_tool_result_is_not_an_update(chat, fake_llm):
    fake_llm.push_aux(reply("Discord thread link", True))
    chat.user(OPENER)
    chat.progress("I'll open the thread.", after_tool=False)
    assert len(fake_llm.aux_requests()) == 1


@pytest.mark.parametrize("result", [
    Text(json.dumps({"title": "Flaky auth test", "needs_context": False}),
         reasoning='I considered "needs_context": true, but the topic is clear.'),
    Text("", reasoning='I considered "needs_context": true, but the topic is clear. {"title": "Flaky auth test"}'),
    Text('{"title": "Flaky auth test", "needs_context": false}\nI ruled out "needs_context": true.'),
])
def test_the_flag_is_read_beside_the_title_not_from_the_models_reasoning(chat, fake_llm, result):
    fake_llm.push_aux(result, reply("Extra title request"))
    chat.user("fix the flaky auth test in login")
    chat.answer("The login test now waits for the callback.")
    assert len(fake_llm.aux_requests()) == 1
    assert chat.stored() == ("Flaky auth test", TitleSource.LLM)


def test_codex_app_server_updates_name_the_chat_but_plans_and_the_answer_do_not_count_as_updates(chat, fake_llm):
    from agent.codex_runtime import make_codex_app_server_event_bridge
    bridge = make_codex_app_server_event_bridge(chat.agent)

    def message(text, **phase):
        bridge({"method": "item/completed",
                "params": {"item": {"type": "agentMessage", "id": text, "text": text, **phase}}})
        wait_for_title_upgrades()

    def tool(call):
        item = {"type": "commandExecution", "id": call, "command": "ls", "cwd": "/"}
        bridge({"method": "item/started", "params": {"item": item}})
        bridge({"method": "item/completed", "params": {"item": {**item, "exitCode": 0, "aggregatedOutput": ""}}})
        wait_for_title_upgrades()

    fake_llm.push_aux(reply("Discord thread link", True), reply("Gateway restart"))
    chat.user(OPENER)
    message("I'll open the thread.")
    tool("a")
    message(PROGRESS)
    assert len(fake_llm.aux_requests()) == 1
    tool("b")
    assert chat.stored() == ("Gateway restart", TitleSource.DERIVED)
    message(ANSWER)
    assert len(fake_llm.aux_requests()) == 2


def test_codex_app_server_phases_tell_an_update_from_the_answer(chat, fake_llm):
    from agent.codex_runtime import make_codex_app_server_event_bridge
    bridge = make_codex_app_server_event_bridge(chat.agent)

    def completed(**item):
        bridge({"method": "item/completed", "params": {"item": item}})
        wait_for_title_upgrades()

    fake_llm.push_aux(reply("Discord thread link", True))
    chat.user(OPENER)
    completed(type="commandExecution", id="a", command="ls", cwd="/", exitCode=0, aggregatedOutput="")
    completed(type="agentMessage", id="b", text=ANSWER, phase="final_answer")
    completed(type="commandExecution", id="c", command="ls", cwd="/", exitCode=0, aggregatedOutput="")
    assert len(fake_llm.aux_requests()) == 1
    fake_llm.push_aux(reply("Gateway restart"))
    completed(type="agentMessage", id="d", text=PROGRESS, phase="commentary")
    assert chat.stored() == ("Gateway restart", TitleSource.DERIVED)


def test_a_subagent_keeps_its_first_goal_as_its_name(chat):
    apply_subagent_title(chat.db, "sess-1", "Audit the billing module", persistence=chat.db)
    apply_subagent_title(chat.db, "sess-1", "Now check the tests", persistence=chat.db)
    assert chat.stored() == ("Subagent: Audit the billing module", TitleSource.DERIVED)


@pytest.mark.parametrize("shared_endpoint", [False, True])
def test_a_real_turn_renames_the_chat_from_its_updates_and_its_answer(tmp_path, monkeypatch, shared_endpoint):
    """A title model on the chat's own local server only gets the answer: it must stay off the wire until then."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    names_during_turn = []

    def model(request):
        wait_for_title_upgrades()
        names_during_turn.append(store.sessions.get_title("linked"))
        step = len(names_during_turn)
        if step == 1:
            return ToolCall("todo_list", text="I'll open the thread.")
        return ToolCall("todo_list", text=PROGRESS) if step == 2 else Text(ANSWER)

    def titler(request):
        asked = request["body"]["messages"][-1]["content"]
        if ANSWER in asked:
            return reply("Gateway restart without dropping sessions")
        return reply("Gateway restart") if PROGRESS in asked else reply("Discord thread link", True)

    with FakeLLMServer(model, aux=titler) as main, FakeLLMServer(aux=titler) as other:
        pin = "" if shared_endpoint else (
            "auxiliary:\n  title_generation:\n    provider: custom\n    model: titles\n"
            f"    base_url: {other.base_url}\n    api_key: sk-fake-e2e\n")
        write_hermes_home(tmp_path, main.base_url, extra_config=pin)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        with open_persistence(profile_scope(home=tmp_path)) as store:
            agent = AIAgent(
                base_url=main.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model", quiet_mode=True,
                skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"], session_id="linked",
                persistence=store)
            assert agent.run_conversation(OPENER)["final_response"] == ANSWER
            wait_for_title_upgrades()

            assert store.sessions.get_title("linked") == "Gateway restart without dropping sessions"
            assert store.sessions.get_title_source("linked") is TitleSource.LLM
            if shared_endpoint:
                assert len(main.aux_requests()) == 2
            else:
                assert names_during_turn[1:] == ["Discord thread link", "Gateway restart"]


def test_a_codex_app_server_turn_starts_the_title_request_it_held_back(tmp_path, monkeypatch):
    from unittest.mock import patch

    from agent.transports.codex_app_server_session import CodexAppServerSession, TurnResult
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    def titler(request):
        asked = request["body"]["messages"][-1]["content"]
        return reply("Gateway restart") if ANSWER in asked else reply("Discord thread link", True)

    with FakeLLMServer(aux=titler) as server:
        write_hermes_home(tmp_path, server.base_url)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        with open_persistence(profile_scope(home=tmp_path)) as store:
            agent = AIAgent(
                base_url=server.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model", quiet_mode=True,
                skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"], session_id="codex",
                persistence=store)
            agent.api_mode = "codex_app_server"
            turn = TurnResult(final_text=ANSWER, projected_messages=[{"role": "assistant", "content": ANSWER}],
                              turn_id="t", thread_id="th")
            with patch.object(CodexAppServerSession, "ensure_started", lambda self: "th"), \
                    patch.object(CodexAppServerSession, "run_turn", lambda self, *a, **k: turn):
                assert agent.run_conversation(OPENER)["final_response"] == ANSWER
            wait_for_title_upgrades()
            assert store.sessions.get_title("codex") == "Gateway restart"
            assert store.sessions.get_title_source("codex") is TitleSource.LLM


def test_a_turn_without_a_reply_does_not_name_the_chat_after_the_notice(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    def titler(request):
        found = "What the assistant found" in request["body"]["messages"][-1]["content"]
        return reply("Model returned no reply") if found else reply("Discord thread link", True)

    with FakeLLMServer(lambda _request: Text(""), aux=titler) as server:
        write_hermes_home(tmp_path, server.base_url)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        with open_persistence(profile_scope(home=tmp_path)) as store:
            agent = AIAgent(
                base_url=server.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model", quiet_mode=True,
                skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"], session_id="empty",
                persistence=store)
            assert agent.run_conversation(OPENER)["turn_exit_reason"] == "empty_response_exhausted"
            wait_for_title_upgrades()
            assert store.sessions.get_title("empty") == "Discord thread link"
            assert store.sessions.get_title_source("empty") is TitleSource.DERIVED
