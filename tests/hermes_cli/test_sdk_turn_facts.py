"""``submit_surface`` and ``one_shot`` reach SDK and native turn hooks with the same value in both isolation modes.

Real plugins, a real agent and a loopback model; the admission's own scopes bind each turn, as
``execute_finite_admission`` and a managed worker do.
"""

import json
import os
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from agent.delegation_context import delegated_child_context
from agent.turn_finalizer import _settle_leftover_steer
from gateway.session_finite import finite_turn_scope
from gateway.session_surface import arm_surface_turn, surface_turn_scope
from hermes_cli import plugins
from hermes_sdk import HookContext, Plugin
from hermes_sdk.hooks import TurnInput, TurnReply, turn
from hermes_sdk.testing import TestHost
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Hang, Text, ToolCall
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_SDK = '''
import json, os
from pathlib import Path
from hermes_sdk import Plugin
from hermes_sdk.hooks import turn
plugin = Plugin()

def log(name, event):
    assert {"submit_surface", "one_shot"} <= event.present
    with (Path(os.environ["HERMES_HOME"]) / "sdk.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps([name, event.user_message, event.submit_surface, event.one_shot, os.getpid()]) + "\\n")

@plugin.on(turn.before_start)
def started(ctx, event):
    log("input", event)

@plugin.on(turn.reply_ready)
def replied(ctx, event):
    log("reply", event)
'''

_NATIVE = '''
import json, os
from pathlib import Path

def register(ctx):
    def log(name):
        def callback(user_message, submit_surface, one_shot, **kwargs):
            with (Path(os.environ["HERMES_HOME"]) / "native.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps([name, user_message, submit_surface, one_shot, os.getpid()]) + "\\n")
        return callback
    ctx.register_hook("pre_llm_call", log("input"))
    ctx.register_hook("post_llm_call", log("reply"))
'''


def _hook_rows(home: Path, mode: str) -> list[list]:
    """``[hook, user_message, submit_surface, one_shot]`` per call; both plugins must have seen the same."""
    seen = []
    for log in ("sdk.jsonl", "native.jsonl"):
        rows = [json.loads(line) for line in (home / log).read_text(encoding="utf-8").splitlines()]
        assert {row[4] != os.getpid() for row in rows} == {mode == "host"}
        seen.append([row[:4] for row in rows])
    assert seen[0] == seen[1]
    return seen[0]


def _run_with_plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, responses: list,
                      scenario: Callable[[FakeLLMServer, Callable[[], AIAgent]], None]) -> list[list]:
    home = _home_with_plugins(tmp_path, monkeypatch, {"sdkfacts": _SDK, "nativefacts": _NATIVE}, isolation=mode)
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    with FakeLLMServer(responses) as model:
        def agent() -> AIAgent:
            return AIAgent(model="fake-model", provider="custom", base_url=model.base_url, api_key="sk-fake-e2e",
                           quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"])
        try:
            assert not manager.failed_loads()
            scenario(model, agent)
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()
    return _hook_rows(home, mode)


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_turn_hooks_carry_how_the_turn_was_submitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    def scenario(_model: FakeLLMServer, agent: Callable[[], AIAgent]) -> None:
        chat = agent()

        def run(text: str, surface: str | None = None, finite: bool | None = False, follow_up: bool = False) -> None:
            with finite_turn_scope(finite), surface_turn_scope({"surface": surface} if surface else None):
                arm_surface_turn(chat, follow_up=follow_up)
                chat.run_conversation(text)

        run("spoken", "voice-live")
        run("typed")  # the same agent keeps nothing of the voice turn
        run("from the hud", "hud")
        run("late steer", "voice-live", follow_up=True)
        run("script", finite=True)
        monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
        run("standalone", finite=None)
        run("admitted beside the marker")
        monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION")
        with finite_turn_scope(True), surface_turn_scope({"surface": "voice-live"}):
            arm_surface_turn(chat)  # the parent's turn, whose context the child runs in
            with delegated_child_context("child"):
                agent().run_conversation("child")

    facts = [["spoken", "voice-live", False], ["typed", None, False], ["from the hud", "hud", False],
             ["late steer", None, False], ["script", None, True], ["standalone", None, True],
             ["admitted beside the marker", None, False], ["child", None, True]]
    rows = _run_with_plugins(tmp_path, monkeypatch, mode, [Text("ok") for _ in range(8)], scenario)
    assert rows == [[name, *fact] for fact in facts for name in ("input", "reply")]


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_live_voice_words_that_join_a_typed_turn_read_voice_live(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """``submit_surface`` is about ``user_message``: as soon as a live voice's words are in it, it says so. Words a
    standard voice chat transcribed (``chained``) are the user's own."""
    leftovers = {"late live": ["live"], "late typed": [None], "late chained": ["chained"], "late mixed": [None, "live"]}
    redirects = {"live fix": "live", "typed fix": None, "chained fix": "chained"}

    def scenario(model: FakeLLMServer, agent: Callable[[], AIAgent]) -> None:
        chat = agent()

        def leave_over(text: str, voices: list[str | None]) -> str:
            for number, voice in enumerate(voices):
                chat.steer(f"{text} {number}", voice=voice)
            result: dict[str, str] = {}
            _settle_leftover_steer(chat, result)
            return result["pending_steer"]

        for text, voices in leftovers.items():
            chat.run_conversation(leave_over(text, voices))
        leave_over("dropped", ["live"])
        chat.run_conversation("other words")  # the hand-back never ran: this turn is not it
        for voice in ("live", "chained"):
            chat._voice_aside_pending = voice
            chat.run_conversation(f"aside submitted {voice}")
        for text, voice in redirects.items():
            asked = len(model.main_requests()) + 1
            fix = threading.Thread(target=lambda: (model.wait_for_requests(asked), chat.redirect(text, voice=voice)))
            fix.start()
            chat.run_conversation("typed")
            fix.join()
        chat.steer("between tools", voice="live")
        history = chat.run_conversation("typed last")["messages"]
        assert any("between tools" in str(row["content"]) for row in history if row["role"] == "user")

    answers = [Text("ok") for _ in range(7)] + [Hang(), Text("ok")] * 3 + [ToolCall("memory"), Text("ok")]
    rows = _run_with_plugins(tmp_path, monkeypatch, mode, answers, scenario)

    def both(text: str, surface: str | None) -> list[list]:
        return [["input", text, surface, False], ["reply", text, surface, False]]

    def corrected(text: str, surface: str | None) -> list[list]:
        words = f"typed\n\nUser correction during the turn: {text}"
        return [["input", "typed", None, False], ["reply", words, surface, False]]

    assert rows == [
        *both("late live 0", "voice-live"), *both("late typed 0", None), *both("late chained 0", None),
        *both("late mixed 0\nlate mixed 1", "voice-live"), *both("other words", None),
        *both("aside submitted live", "voice-live"), *both("aside submitted chained", None),
        *corrected("live fix", "voice-live"), *corrected("typed fix", None), *corrected("chained fix", None),
        *both("typed last", None)]  # the steer is a row of its own, not part of user_message


def test_a_plugin_test_can_set_the_facts_or_leave_them_out() -> None:
    plugin = Plugin()
    seen: list[tuple[str | None, bool]] = []

    @plugin.on(turn.before_start)
    def started(ctx: HookContext, event: TurnInput) -> None:
        seen.append((event.submit_surface, event.one_shot))

    @plugin.on(turn.reply_ready)
    def replied(ctx: HookContext, event: TurnReply) -> None:
        seen.append((event.submit_surface, event.one_shot))

    with TestHost(plugin) as host:
        for facts in ({}, {"submit_surface": "voice-live", "one_shot": True}):
            host.fire_hook(turn.before_start, {
                "user_message": "hi", "conversation_history": [], "is_first_turn": True, **facts})
            host.fire_hook(turn.reply_ready, {
                "user_message": "hi", "assistant_response": "ok", "conversation_history": [], **facts})
    assert seen == [(None, False)] * 2 + [("voice-live", True)] * 2
