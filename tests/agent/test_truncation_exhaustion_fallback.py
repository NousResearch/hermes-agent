"""A route that is cut off on every attempt hands the turn to the configured fallback.

Before, a primary answering ``finish_reason=length`` on all 4 continuation attempts (or on every
truncated-tool-call retry) ended the turn with the fallback chain never consulted.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.error_classifier import FailoverReason
from hermes_constants import PARTIAL_STREAM_STUB_ID
from tests.agent.test_run_agent import _mock_response, _mock_tool_call

PARTS = ["part one.", "part two.", "part three.", "part four."]


@pytest.fixture()
def loop_agent():
    from run_agent import AIAgent
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
            quiet_mode=True, skip_context_files=True, skip_memory=True,
        )
    a.client = MagicMock()
    a._cached_system_prompt = "You are helpful."
    a._use_prompt_caching = False
    a.compression_enabled = False
    return a


def _run(agent, responses, *, fallbacks, codex_fallback=False):
    """Drive one turn; returns (result, activation reasons, request message lists)."""
    agent._fallback_chain = [{"provider": "openrouter", "model": f"backup/{i}"} for i in range(fallbacks)]
    agent._fallback_index = 0
    reasons, requests, pending = [], [], list(responses)

    def _activate(reason=None, **_kw):
        if agent._fallback_index >= fallbacks:
            return False
        reasons.append(reason)
        agent._fallback_index += 1
        agent.model = "backup/model"
        if codex_fallback:
            agent.api_mode, agent._interruptible_api_call = "codex_responses", lambda _kw: pending.pop(0)
        return True

    def _create(**kwargs):
        requests.append([(m["role"], m["content"]) for m in kwargs["messages"] if m["role"] != "system"])
        response = pending.pop(0)
        return response() if callable(response) else response

    agent.client.chat.completions.create.side_effect = _create
    with (
        patch.object(agent, "_try_activate_fallback", side_effect=_activate),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("write a report")
    assert pending == []
    return result, reasons, requests


def _cut(content, **extra):
    return _mock_response(content=content, finish_reason="length", **extra)


def _cut_tool_call():
    return _cut("", tool_calls=[_mock_tool_call(name="terminal", arguments='{"command": "echo PARTI')])


@pytest.mark.parametrize("cut, final, tail", [
    # Visible text: the fallback continues it, each piece delivered exactly once.
    ([_cut(p) for p in PARTS], "\n".join([*PARTS, "The end."]), ("assistant", PARTS[-1])),
    # No visible text / only cut-off calls: the fallback gets the plain request.
    ([_cut("") for _ in PARTS], "The end.", None),
    ([_cut_tool_call() for _ in range(5)], "The end.", None),
], ids=["text", "no-visible-text", "tool-call"])
def test_exhausted_route_hands_the_turn_to_the_fallback(loop_agent, cut, final, tail):
    result, reasons, requests = _run(loop_agent, [*cut, _mock_response(content="The end.")], fallbacks=1)

    assert reasons == [FailoverReason.incomplete_response]
    assert (result["completed"], result["final_response"]) == (True, final)
    if tail:
        assert requests[-1][-2] == tail and requests[-1][-1][0] == "user"
    else:
        assert requests[-1] == [("user", "write a report")]


@pytest.mark.parametrize("cut_route, partial", [
    ([_cut(p) for p in PARTS], True), ([_cut_tool_call() for _ in range(5)], False),
], ids=["text", "tool-call"])
def test_chain_that_truncates_throughout_ends_after_every_route_was_asked(loop_agent, cut_route, partial):
    """More fallbacks than ``api_max_retries``: each still gets its full attempts, then the turn ends
    with the partial text rather than on the restart bound with nothing."""
    loop_agent._api_max_retries = 1
    result, reasons, _ = _run(loop_agent, cut_route * 4, fallbacks=3)

    assert len(reasons) == 3
    assert result["completed"] is False and result["partial"] is True
    if partial:
        assert result["final_response"].count(PARTS[0]) == 4
        assert result["error"] == "Response remained truncated after 4 continuation attempts"


def _flagged(content="", *, finish_reason="length", **flags):
    response = _mock_response(content=content, finish_reason=finish_reason)
    vars(response).update(flags)
    return response


def _codex_cut(text):
    item = SimpleNamespace(type="message", status="in_progress", content=[SimpleNamespace(type="output_text", text=text)])
    return SimpleNamespace(output=[item], usage=None, status="in_progress", model="backup/0")


LOOP = "the very same sentence again.\n" * 2000
ENDINGS = {
    "tool-call-cut": lambda _a: [_cut_tool_call() for _ in range(5)],
    "thinking-only": lambda _a: [_cut("<think>hmm</think>")],
    "repetition": lambda _a: [_cut(LOOP)],
    "repetition-at-stop": lambda _a: [_mock_response(content=LOOP)],
    "runaway-cut": lambda _a: [_flagged("again again", _runaway_repetition=True)],
    "overflow": lambda _a: [_flagged(id=PARTIAL_STREAM_STUB_ID, _overflow_terminal=True)],
    "scratchpad": lambda _a: [_mock_response(content="<REASONING_SCRATCHPAD>hmm") for _ in range(3)],
    "invalid": lambda _a: [_flagged(choices=None)],
    "blank": lambda _a: [_mock_response(content="") for _ in range(2)],
    "codex-incomplete": lambda _a: [_codex_cut(f"codex {i}.") for i in range(3)],
    "stop": lambda a: [a.interrupt],
}


@pytest.mark.parametrize("ending", ENDINGS)
def test_every_ending_after_the_handoff_keeps_the_text_already_shown(loop_agent, ending):
    loop_agent._api_max_retries = 1
    result, reasons, _ = _run(loop_agent, [*[_cut(p) for p in PARTS], *ENDINGS[ending](loop_agent)],
                              fallbacks=1, codex_fallback=ending == "codex-incomplete")

    shown = "\n".join(PARTS)
    assert len(reasons) == 1 and result["completed"] is (ending == "blank")  # as on a single route
    text, notice = result["final_response"][:len(shown)], result["final_response"][len(shown):].strip()
    assert text == shown and PARTS[0] not in notice + str(result.get("error") or "")
    # A stop's text is a marker chat surfaces hide; every other ending still says what happened.
    assert bool(notice) == (ending != "stop")
    # One settled reply right after the request, no "continue" nudge for the next turn to obey.
    contents = [m["content"] for m in result["messages"]]
    assert contents[:2] == ["write a report", shown]
    assert not any("previous response was truncated" in str(c) for c in contents)


def test_a_refusal_still_discards_the_turn(loop_agent):
    result, _, _ = _run(loop_agent, [*[_cut(p) for p in PARTS], _mock_response(content="no", finish_reason="content_filter")],
                        fallbacks=1)
    assert PARTS[0] not in result["final_response"] and result["messages"] == []


def _budget(agent, calls):
    from run_agent import IterationBudget
    agent.max_iterations, agent.iteration_budget = calls, IterationBudget(calls)


def test_empty_cut_offs_do_not_hide_the_handoff(loop_agent):
    """One visible part and four empty cut-offs: the last allowed call still ends on the shown text."""
    _budget(loop_agent, 4)
    result, reasons, _ = _run(loop_agent, [_cut(PARTS[0]), *[_cut("") for _ in range(4)]], fallbacks=1)
    assert (len(reasons), result["final_response"]) == (1, PARTS[0])
    assert [m["content"] for m in result["messages"]] == ["write a report", PARTS[0]]


@pytest.mark.parametrize("on_fallback, extra", [([_cut("part five.")], "\npart five."), ([_cut_tool_call() for _ in range(5)], "")],
                         ids=["text", "tool-call"])
def test_spent_budget_ends_the_turn_instead_of_asking_another_fallback(loop_agent, on_fallback, extra):
    _budget(loop_agent, 4)
    result, reasons, _ = _run(loop_agent, [*[_cut(p) for p in PARTS], *on_fallback], fallbacks=3)
    shown = "\n".join(PARTS) + extra
    assert len(reasons) == 1 and loop_agent.iteration_budget.used == 4
    assert result["final_response"].startswith(shown)
    assert [m["content"] for m in result["messages"]] == ["write a report", shown]


def test_no_fallback_and_full_window_keep_their_own_ending(loop_agent):
    """Controls, green before the fix too."""
    result, reasons, _ = _run(loop_agent, [_cut(p) for p in PARTS], fallbacks=0)
    assert (reasons, result["final_response"]) == ([], "\n".join(PARTS))
    assert result["error"] == "Response remained truncated after 4 continuation attempts"

    full = {"prompt_tokens": 10**7, "completion_tokens": 5, "total_tokens": 10**7 + 5}
    result, reasons, _ = _run(loop_agent, [_cut(PARTS[0], usage=full)], fallbacks=1)
    assert reasons == [] and "Context window full" in result["final_response"]


def test_stopped_turn_never_switches_route():
    from agent.turn_retry_state import TurnRetryState
    from agent.turn_truncation import _hand_exhausted_to_fallback
    stopped = SimpleNamespace(
        _interrupt_requested=True, _has_pending_fallback=lambda: True,
        _try_activate_fallback=lambda **_kw: pytest.fail("a stopped turn switched route"),
    )
    assert not _hand_exhausted_to_fallback(SimpleNamespace(agent=stopped, window_filled=None, out_of_calls=False), TurnRetryState())
