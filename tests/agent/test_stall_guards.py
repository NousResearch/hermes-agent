"""Runtime anti-stall guards (agent.stall_guards).

Two guards, both notice/re-prompt-only:

1. Identical-call loop breaker — ``ToolCallGuardrailController.observe_call``
   appends a compact notice to the tool RESULT on the 3rd consecutive call
   with identical (tool, canonical args) AND an identical result. It never
   blocks execution, exempts legitimately-repeatable pollers, and resets on
   any change of args, tool, or result — and per turn.

2. Said-continue-but-stopped detector — ``trailing_continue_intent`` flags a
   short reply that ENDS on an announced next action, feeding the existing
   bounded intent-ack continuation path (no new recovery machinery).

These assert behavior contracts, not message snapshots.
"""

import pytest

from agent.agent_runtime_helpers import trailing_continue_intent
from agent.tool_guardrails import (
    IDENTICAL_RESULT_STUB_MIN_CHARS,
    STALL_GUARD_IDENTICAL_CALL_THRESHOLD,
    ToolCallGuardrailController,
)


def _observe_n(controller, n, tool="web_search", args=None, result="same result"):
    notices = []
    for _ in range(n):
        notices.append(
            controller.observe_call(tool, args or {"query": "x"}, result).notice
        )
    return notices


# ── identical-call loop breaker ────────────────────────────────────────────


def test_keeps_firing_past_threshold():
    c = ToolCallGuardrailController()
    notices = _observe_n(c, 4)
    assert notices[3] is not None
    assert "4th" in notices[3]


def test_does_not_fire_when_arguments_differ():
    c = ToolCallGuardrailController()
    for i in range(5):
        notice = c.observe_call(
            "web_search", {"query": f"q{i}"}, "same result"
        ).notice
        assert notice is None


def test_does_not_fire_when_results_differ():
    c = ToolCallGuardrailController()
    for i in range(5):
        notice = c.observe_call(
            "terminal", {"command": "poll-status"}, f"output {i}"
        ).notice
        assert notice is None


def test_streak_resets_when_a_different_call_intervenes():
    c = ToolCallGuardrailController()
    assert _observe_n(c, 2)[-1] is None
    # Different tool breaks the consecutive streak.
    assert c.observe_call("read_file", {"path": "/a"}, "data").notice is None
    # Two more of the original are a fresh streak of 2 — still no notice.
    assert all(n is None for n in _observe_n(c, 2))


def test_arg_canonicalization_ignores_key_order():
    c = ToolCallGuardrailController()
    r = "same"
    assert c.observe_call("t", {"a": 1, "b": 2}, r).notice is None
    assert c.observe_call("t", {"b": 2, "a": 1}, r).notice is None
    assert c.observe_call("t", {"a": 1, "b": 2}, r).notice is not None


def test_allowlisted_pollers_never_fire():
    c = ToolCallGuardrailController()
    for tool in ("process_manage", "vendor_get_result", "job_poll"):
        for _ in range(STALL_GUARD_IDENTICAL_CALL_THRESHOLD + 2):
            assert c.observe_call(tool, {"id": "j1"}, "Generating").notice is None




def test_resets_per_turn():
    c = ToolCallGuardrailController()
    assert _observe_n(c, 2)[-1] is None
    c.reset_for_turn()
    # Streak restarted: two more identical calls still under threshold.
    assert all(n is None for n in _observe_n(c, 2))
    # Third after the reset fires.
    assert _observe_n(c, 1)[-1] is not None


def test_never_blocks_execution():
    # The guard is observational only: before_call still allows the call even
    # after the notice fires repeatedly.
    c = ToolCallGuardrailController()
    _observe_n(c, 6)
    decision = c.before_call("web_search", {"query": "x"})
    assert decision.allows_execution


# ── result-append integration (AIAgent._append_guardrail_observation) ─────


def _fake_agent(stall_guards=True):
    from types import SimpleNamespace

    from run_agent import AIAgent

    agent = SimpleNamespace(
        _tool_guardrails=ToolCallGuardrailController(),
        _stall_guards=stall_guards,
        _tool_guardrail_halt_decision=None,
    )
    agent._stall_guards_enabled = lambda: AIAgent._stall_guards_enabled(agent)
    agent._set_tool_guardrail_halt = (
        lambda decision: AIAgent._set_tool_guardrail_halt(agent, decision)
    )
    agent._append = (
        lambda name, args, result, failed=False, tool_call_id="": (
            AIAgent._append_guardrail_observation(
                agent, name, args, result, failed=failed, tool_call_id=tool_call_id
            )
        )
    )
    return agent


def test_notice_appended_to_third_identical_result():
    agent = _fake_agent()
    args = {"query": "hermes"}
    r1 = agent._append("web_search", args, "results")
    r2 = agent._append("web_search", args, "results")
    r3 = agent._append("web_search", args, "results")
    assert "hermes note" not in r1
    assert "hermes note" not in r2
    assert "hermes note" in r3
    assert r3.startswith("results")  # notice appended, result preserved


def test_config_gate_disables_notice():
    agent = _fake_agent(stall_guards=False)
    args = {"query": "hermes"}
    for _ in range(4):
        result = agent._append("web_search", args, "results")
    assert "hermes note" not in result


def test_notice_streak_keys_on_raw_result_not_annotated_result():
    # The idempotent-no-progress warning suffix (whose count changes per call)
    # must not defeat result-identity matching: web_search is not in the
    # idempotent set by default, but read_file is — its results gain a
    # changing "[Tool loop warning: ...count=N...]" suffix from after_call,
    # and the streak must still be recognized from the raw result.
    agent = _fake_agent()
    args = {"path": "/tmp/x"}
    outs = [agent._append("read_file", args, "contents") for _ in range(3)]
    assert "hermes note" in outs[2]


# ── result-reference stubbing (byte-identical duplicate results) ──────────


_BIG = "x" * IDENTICAL_RESULT_STUB_MIN_CHARS  # exactly at the stub threshold


def test_stub_on_second_identical_call_first_full():
    agent = _fake_agent()
    args = {"query": "hermes"}
    r1 = agent._append("web_search", args, _BIG, tool_call_id="call_1")
    r2 = agent._append("web_search", args, _BIG, tool_call_id="call_2")
    assert r1 == _BIG  # first occurrence always enters context whole
    assert r2 != _BIG
    assert "byte-identical" in r2
    assert "web_search" in r2
    assert "call_1" in r2  # references the FIRST occurrence in the streak
    assert len(r2) < len(_BIG)


def test_changed_result_resets_streak_then_stub_references_new_first():
    agent = _fake_agent()
    args = {"id": "job"}
    agent._append("web_search", args, _BIG, tool_call_id="a")
    changed = _BIG + "done"
    r2 = agent._append("web_search", args, changed, tool_call_id="b")
    assert r2 == changed
    r3 = agent._append("web_search", args, changed, tool_call_id="c")
    assert "byte-identical" in r3
    assert "tool_call_id b" in r3  # new streak's first occurrence, not 'a'


@pytest.mark.parametrize("left, kept", [
    pytest.param(_BIG, True, id="intact"),
    pytest.param("[read_file] excerpt", False, id="excerpt"),
    pytest.param("y" * len(_BIG), False, id="rewritten"),
    pytest.param(None, False, id="checkpoint"),
])
def test_repeat_after_compaction_never_points_at_a_dropped_result(left, kept):
    """The excerpt left for a dropped page says to re-read it; a stub naming that excerpt was a dead end.
    A result still whole in the compacted history keeps its stub. None: a provider checkpoint replaced it all."""
    from agent.compaction.conversation_compression import _reset_read_dedup_caches

    agent, args = _fake_agent(), {"path": "/tmp/x", "offset": 1, "limit": 400}
    agent._append("read_file", args, _BIG, tool_call_id="c1")
    history = None if left is None else [{"role": "tool", "tool_call_id": "c1", "content": left}]
    _reset_read_dedup_caches("t", session_id="s", agent=agent, messages=history)
    again = agent._append("read_file", args, _BIG, tool_call_id="c2")
    assert ("tool_call_id c1" in again) if kept else again.startswith(_BIG)
    third = agent._append("read_file", args, _BIG, tool_call_id="c3")
    assert f"tool_call_id {'c1' if kept else 'c2'}" in third  # names a copy that is in context
    assert "3rd consecutive identical call" in third  # the loop count survives the boundary


def test_no_stub_below_min_chars():
    agent = _fake_agent()
    small = "x" * (IDENTICAL_RESULT_STUB_MIN_CHARS - 1)
    args = {"query": "hermes"}
    agent._append("web_search", args, small, tool_call_id="c1")
    r2 = agent._append("web_search", args, small, tool_call_id="c2")
    assert "byte-identical" not in r2
    assert r2.startswith(small)  # full payload kept (pre-existing warning suffix allowed)


def test_no_stub_for_error_results():
    agent = _fake_agent()
    err = "Error executing tool: " + _BIG
    args = {"command": "boom"}
    agent._append("terminal", args, err, failed=True, tool_call_id="c1")
    r2 = agent._append("terminal", args, err, failed=True, tool_call_id="c2")
    assert "byte-identical" not in r2
    assert r2.startswith(err)  # models must see fresh errors whole


def test_pollers_get_stub_but_never_loop_notice():
    agent = _fake_agent()
    args = {"id": "job1"}
    results = [
        agent._append("vendor_get_result", args, _BIG, tool_call_id=f"c{i}")
        for i in range(4)
    ]
    assert results[0] == _BIG
    for r in results[1:]:
        assert "byte-identical" in r  # stubbed: unchanged poll saves context
        assert "consecutive identical call" not in r  # notice stays exempt


def test_third_identical_call_gets_stub_plus_loop_notice():
    agent = _fake_agent()
    args = {"query": "hermes"}
    agent._append("web_search", args, _BIG, tool_call_id="c1")
    agent._append("web_search", args, _BIG, tool_call_id="c2")
    r3 = agent._append("web_search", args, _BIG, tool_call_id="c3")
    assert "byte-identical" in r3  # stub replaces the payload
    assert "3rd consecutive identical call" in r3  # notice appended after it
    assert r3.index("byte-identical") < r3.index("3rd consecutive")


def test_stub_carries_spillover_path_when_first_result_persisted():
    agent = _fake_agent()
    args = {"query": "big"}
    agent._tool_guardrails.record_persisted_result(
        "c1", "/home/u/.hermes/cache/spillover/c1.txt"
    )
    agent._append("web_search", args, _BIG, tool_call_id="c1")
    r2 = agent._append("web_search", args, _BIG, tool_call_id="c2")
    assert "/home/u/.hermes/cache/spillover/c1.txt" in r2


def test_stub_includes_args_summary_for_compression_safety():
    agent = _fake_agent()
    args = {"query": "hermes result stubbing", "limit": 5}
    agent._append("web_search", args, _BIG, tool_call_id="c1")
    r2 = agent._append("web_search", args, _BIG, tool_call_id="c2")
    # Canonical-args preview so the model knows WHAT the call was even if
    # the referenced message is later evicted by compression.
    assert "hermes result stubbing" in r2


def test_stub_args_summary_truncated_to_120_chars():
    c = ToolCallGuardrailController()
    args = {"query": "q" * 500}
    assert c.observe_call("web_search", args, _BIG, tool_call_id="c1").stub is None
    stub = c.observe_call("web_search", args, _BIG, tool_call_id="c2").stub
    assert stub is not None
    args_part = stub.split("Args: ", 1)[1]
    assert len(args_part) < 200  # ~120-char preview + ellipsis + closer


def test_config_off_disables_stub():
    agent = _fake_agent(stall_guards=False)
    args = {"query": "hermes"}
    agent._append("web_search", args, _BIG, tool_call_id="c1")
    r2 = agent._append("web_search", args, _BIG, tool_call_id="c2")
    assert "byte-identical" not in r2
    assert r2.startswith(_BIG)


def test_streak_reset_by_different_call_means_next_identical_is_full():
    agent = _fake_agent()
    args = {"query": "hermes"}
    agent._append("web_search", args, _BIG, tool_call_id="c1")
    agent._append("read_file", {"path": "/a"}, "other", tool_call_id="c2")
    r3 = agent._append("web_search", args, _BIG, tool_call_id="c3")
    assert "byte-identical" not in r3
    assert r3.startswith(_BIG)  # fresh streak — first occurrence full again


def test_multimodal_content_never_stubbed_and_breaks_streak():
    c = ToolCallGuardrailController()
    args = {"path": "/img.png"}
    assert c.observe_call("vision", args, _BIG, tool_call_id="c1").stub is None
    # Non-string (multimodal) results never form or extend a streak.
    obs = c.observe_call("vision", args, None, tool_call_id="c2")
    assert obs.stub is None
    assert c.observe_call("vision", args, _BIG, tool_call_id="c3").stub is None


def test_extract_persisted_path_round_trip():
    # The stub's spillover reference is parsed from the <persisted-output>
    # block that maybe_persist_tool_result builds — assert the round trip.
    from tools.results import (
        _build_persisted_message,
        extract_persisted_path,
    )

    block = _build_persisted_message("preview", True, 50_000, "/tmp/spill/x.txt")
    assert extract_persisted_path(block) == "/tmp/spill/x.txt"
    assert extract_persisted_path("plain result") is None


# ── said-continue-but-stopped detector ─────────────────────────────────────


def test_detects_trailing_let_me_now():
    assert trailing_continue_intent("Found the config file. Let me now update it.")


def test_detects_trailing_i_will_now():
    assert trailing_continue_intent("The tests pass. I will now push the branch.")
    assert trailing_continue_intent("Good. I'll now run the linter")


def test_detects_trailing_next_i():
    assert trailing_continue_intent("Done with step one. Next, I check the logs")
    assert trailing_continue_intent("Step one complete. Next: I run the tests")


def test_ignores_intent_followed_by_more_content():
    # Intent phrase mid-message with substantive content after it — the model
    # already continued; nothing dangling.
    assert not trailing_continue_intent(
        "I will now explain the tradeoffs. First, caching: the design keeps "
        "the prefix stable. Second, alternation: roles must strictly alternate."
    )


def test_ignores_long_substantive_replies():
    long_reply = ("Here is the full analysis. " * 30) + "Let me now summarize."
    assert not trailing_continue_intent(long_reply)


def test_ignores_plain_final_answers():
    assert not trailing_continue_intent("The answer is 42.")
    assert not trailing_continue_intent("All tests pass and the branch is pushed.")
    assert not trailing_continue_intent("")
    assert not trailing_continue_intent(None)


def test_ignores_conversational_future_offers():
    # "I will" without the immediate-action shape must not trip the guard.
    assert not trailing_continue_intent(
        "I can help with that tomorrow if you'd like."
    )
    assert not trailing_continue_intent(
        "If you want, I will happily review the PR once CI is green. Just say so!"
    )


def test_detects_action_verb_ending_on_colon():
    # Replies that stop exactly where the tool call should have followed (seen
    # from MiniMax-M3 on a Feishu gateway session, eight turns in a row).
    assert trailing_continue_intent("Running it now:")
    assert trailing_continue_intent("You're right, I stalled. Doing it now:")
    assert trailing_continue_intent("Not stuck \u2014 I keep talking instead of running. Doing it now, actually:")
    assert trailing_continue_intent(
        "Got it \u2014 showing my work live. Running all 9 contact lookups in parallel right now:"
    )
    assert trailing_continue_intent("Right, doing it now \u2014 actual tool calls in this message:")
    assert trailing_continue_intent(
        "You're right \u2014 I stalled. Let me actually do the work, not just talk about it. "
        "Pulling the tasklist members and each user's status:"
    )


def test_detects_promise_ending_on_colon():
    assert trailing_continue_intent("Crashed twice. Let me try once more:")
    assert trailing_continue_intent(
        "Yes \u2014 that's exactly what happened. The call crashed mid-response. "
        "Let me re-pull from the tasklist and check each user's status:"
    )
    assert trailing_continue_intent("Noted. Now let me actually do the pull:")
    assert trailing_continue_intent(
        "Let me try once more \u2014 if it crashes again, I'll just give you what I already have:"
    )
    assert trailing_continue_intent("Fetching the latest numbers\u2026")


def test_ignores_action_verbs_without_the_dangling_colon():
    # Same verbs in ordinary sentences: nothing is dangling.
    assert not trailing_continue_intent("Running now means the job is active.")
    assert not trailing_continue_intent("I checked the list now and nothing is overdue.")
    assert not trailing_continue_intent("Checking the logs: nothing found.")
    assert not trailing_continue_intent("Not now. Ask me again tomorrow and I will check then.")
    assert not trailing_continue_intent("Let me know if you need anything else.")
    assert not trailing_continue_intent("Here is what I found: 3 tasks overdue.")
    assert not trailing_continue_intent("Done. The roster has 9 members: Alvin, Lewis and seven others.")


# ── batch-cycle loop breaker (port of can1357/oh-my-pi#10521) ───────────────


def test_repeating_two_call_cycle_fires_notice_and_then_steers():
    """An A,B,A,B,... cycle of identical (args, result) pairs defeats the
    consecutive streak (every alternation resets it) but must still be caught:
    notice at the threshold-th lap, steer (never a halt, #96247) at no_progress_block_after laps."""
    from agent.tool_guardrails import ToolCallGuardrailConfig

    c = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    pairs = (({"command": "make build"}, "error: X\n"),
             ({"command": "tail -5 build.log"}, "still broken\n"))
    first_notice_call = None
    steer = None
    calls = 0
    for _ in range(30):
        for args, result in pairs:
            calls += 1
            observation = c.observe_call("terminal", args, result)
            if observation.notice is not None and first_notice_call is None:
                first_notice_call = calls
                assert "cycle" in observation.notice
            steer = steer or observation.steer
        if steer is not None:
            break
    # Notice on the last call of the threshold-th lap (period 2 × threshold 3).
    assert first_notice_call == 2 * STALL_GUARD_IDENTICAL_CALL_THRESHOLD
    assert steer is not None and steer.code == "identical_cycle_steer" and not steer.should_halt
    assert c.halt_decision is None


def test_cycle_guard_stays_silent_for_progressing_and_poller_cycles():
    """A cycle whose results change every lap is real work; a cycle made only
    of poller-exempt tools is legitimate waiting. Neither may fire."""
    from agent.tool_guardrails import ToolCallGuardrailConfig

    progressing = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    for i in range(20):
        for args in ({"command": "make"}, {"command": "tail log"}):
            assert progressing.observe_call("terminal", args, f"output {i}").notice is None
    assert progressing.halt_decision is None

    pollers = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    for _ in range(20):
        for args in ({"action": "poll", "session_id": "a"}, {"action": "poll", "session_id": "b"}):
            assert pollers.observe_call("process_manage", args, "running").notice is None
    assert pollers.halt_decision is None


# ── promoted-reasoning plan-tail detector (#111761) ─────────────────────────


def test_promoted_reasoning_detector_catches_first_person_plan_tails():
    from agent.agent_runtime_helpers import promoted_reasoning_announces_action

    # Verbatim tails from the #111761 thread — none match the narrow visible-content detector.
    for tail in (
        "Let me batch the terminal calls and run them in parallel.",
        "...Let me load the doctrine skill first, then run checks.",
        "Initial hypothesis: the config is stale. I need to check the log.",
        "I'm going to run the tests now",
        "嗯，长度合适。Let me check the file first.",
    ):
        assert not trailing_continue_intent(tail), tail
        assert promoted_reasoning_announces_action(tail), tail
    # Long monologue: only the tail decides (no 400-char cap on this path).
    assert promoted_reasoning_announces_action(("Thinking about the task. " * 60) + "Let me read the file.")


def test_promoted_reasoning_detector_ignores_stated_answers():
    from agent.agent_runtime_helpers import promoted_reasoning_announces_action

    for text in (
        "The answer is 42.",
        "Let me check the arithmetic. 6 times 7 is 42, so the answer is 42.",
        "If you want, I will happily review the PR once CI is green. Just say so!",
        "structured reasoning answer",
        "",
        None,
    ):
        assert not promoted_reasoning_announces_action(text), text


def test_promoted_reasoning_detector_catches_thai_plan_tails():
    from agent.agent_runtime_helpers import promoted_reasoning_announces_action

    # Thai is unsegmented (no spaces between words), so the tail-boundary check falls back to
    # sentence punctuation, an em/en dash, or a run of ellipsis dots (#116495).
    for tail in (
        "พร้อมแล้ว — จะให้ผมส่ง JANUS...",  # verbatim tail from the issue
        "ผมจะตรวจโค้ดให้เดี๋ยวนี้เลยครับ",
        "เข้าใจแล้ว. ต่อไปจะลองรันเทสต์ดูครับ",
        "คิดอยู่… ขอเริ่มจากไฟล์แรกก่อนนะครับ",
        "บั๊กอยู่ตรงนี้\nจะแก้ให้เลยครับ",
    ):
        assert promoted_reasoning_announces_action(tail), tail


def test_promoted_reasoning_detector_ignores_thai_stated_answers():
    from agent.agent_runtime_helpers import promoted_reasoning_announces_action

    for text in (
        "คำตอบคือ 42 ครับ",  # "the answer is 42"
        "ตรวจสอบแล้ว. คำตอบคือ 42 ครับ",
        "พรุ่งนี้จะฝนตกทั่วประเทศ",  # "tomorrow it will rain" — not a first-person action verb
    ):
        assert not promoted_reasoning_announces_action(text), text
