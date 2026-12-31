"""Live-voice hand-offs to Hermes turns (``speech.voice.live_delegation``): the contract a CLI or
Discord Grok Voice call depends on, driven through the controller with a recording session and
turn runner."""

from __future__ import annotations

import json

import pytest

from speech.voice.live_delegation import FULL_ANSWER_POINTER, SPOKEN_WORD_CAP, LiveDelegationController


class _Session:
    alive = True
    last_response_spoke = False

    def __init__(self):
        self.outputs: list[tuple[str, dict, bool]] = []
        self.spoken: list[str] = []
        self.notes: list[str] = []

    def send_function_output(self, call_id, output, *, respond=True):
        self.outputs.append((call_id, output, respond))

    def speak_verbatim(self, text):
        self.spoken.append(text)
        return True

    def system_note(self, text):
        self.notes.append(text)
        return True


class _Runner:
    def __init__(self):
        self.submitted: list[str] = []
        self.interrupts = 0
        self.busy = False
        self.withdrawn: list[str] = []

    def submit(self, task):
        self.submitted.append(task)
        self.busy = True
        return True

    def interrupt(self):
        self.interrupts += 1

    def is_busy(self):
        return self.busy

    def is_queue_empty(self):
        return True

    def withdraw(self, texts):
        self.withdrawn.extend(texts)


@pytest.fixture
def call():
    session, runner = _Session(), _Runner()
    ctrl = LiveDelegationController(session, runner)

    def _call(name, call_id, **args):
        ctrl.on_function_call(name, call_id, json.dumps(args))
    return ctrl, session, runner, _call


def test_ask_runs_a_turn_and_its_answer_is_spoken_verbatim(call):
    ctrl, session, runner, tool = call
    tool("ask_hermes", "c1", request="list the files here")
    assert runner.submitted == ["list the files here"]
    # Handed off without a word: the voice gets a turn to restate the task.
    assert session.outputs == [("c1", {"status": "working"}, True)]

    assert ctrl.on_turn_complete("list the files here", "There are **two** files: `a.txt` and b.md.")
    assert session.spoken == ["There are two files: a.txt and b.md."]
    assert session.notes and session.notes[-1].startswith("Status (do not read out): the task is finished")
    assert not ctrl.consult_active


def test_second_ask_while_working_is_refused_and_a_steer_redirects_the_same_task(call):
    ctrl, session, runner, tool = call
    tool("ask_hermes", "c1", request="book a table for two on Friday")
    assert ctrl.claim_turn("book a table for two on Friday")  # the surface starts its turn
    tool("ask_hermes", "c2", request="what's the weather")
    assert runner.submitted == ["book a table for two on Friday"]
    assert session.outputs[-1][1]["status"] == "busy"

    tool("steer_hermes", "c3", message="make it Thursday")
    assert runner.interrupts == 1 and runner.submitted[-1] == "make it Thursday"
    assert session.outputs[-1] == ("c3", {"status": "steered"}, True)
    # The interrupted predecessor is never the result; the steered turn is, under either text.
    assert not ctrl.on_turn_complete("book a table for two on Friday", "partial", interrupted=True)
    assert ctrl.consult_active
    assert ctrl.on_turn_complete("make it Thursday", "Booked for Thursday at 7.")
    assert session.spoken == ["Booked for Thursday at 7."]


def test_cancelled_task_is_swallowed_silently(call):
    ctrl, session, runner, tool = call
    tool("ask_hermes", "c1", request="research e-bikes")
    assert ctrl.claim_turn("research e-bikes")
    tool("cancel_hermes", "c2")
    assert runner.interrupts == 1
    assert session.outputs[-1] == ("c2", {"status": "cancelled"}, True)
    assert not ctrl.consult_active
    assert ctrl.on_turn_complete("research e-bikes", "Operation interrupted", interrupted=True)
    assert session.spoken == []


def test_cancel_with_no_tracked_task_answers_honestly(call):
    """A cancel with nothing tracked (every conversation-only cancel on these surfaces, where
    ask_hermes is absent) must not confirm a stop that did not happen: the agent may be running
    work from before the call that this controller does not track."""
    ctrl, session, runner, tool = call
    tool("cancel_hermes", "c1")
    assert runner.interrupts == 0
    call_id, output, _respond = session.outputs[-1]
    assert call_id == "c1"
    assert output["status"] == "no_task"
    assert output["status"] != "cancelled"


def test_repeated_cancel_while_the_interrupted_turn_drains_stays_cancelled(call):
    """While a cancelled task's interrupted turn has not finished, a repeat cancel must confirm
    idempotently (the task IS cancelled), never answer no_task or interrupt again."""
    ctrl, session, runner, tool = call
    tool("ask_hermes", "c1", request="research e-bikes")
    assert ctrl.claim_turn("research e-bikes")
    tool("cancel_hermes", "c2")
    assert session.outputs[-1] == ("c2", {"status": "cancelled"}, True)
    tool("cancel_hermes", "c3")
    assert session.outputs[-1] == ("c3", {"status": "cancelled"}, True)
    assert runner.interrupts == 1  # the repeat never interrupts an unrelated turn


def test_long_answer_is_cut_for_speech_but_keeps_the_question_it_asks():
    session, runner = _Session(), _Runner()
    ctrl = LiveDelegationController(session, runner)
    ctrl.on_function_call("ask_hermes", "c1", json.dumps({"request": "compare five e-bikes"}))
    body = " ".join(f"Bike {i} has a range of {i}0 miles and weighs {i}5 pounds." for i in range(1, 15))
    assert ctrl.on_turn_complete("compare five e-bikes", f"{body} Which one would you like?")
    spoken = session.spoken[0]
    assert len(spoken.split()) < SPOKEN_WORD_CAP
    assert FULL_ANSWER_POINTER in spoken and spoken.endswith("Which one would you like?")


def test_cancelling_a_task_still_queued_withdraws_it_and_interrupts_nothing(call):
    """Queued behind a typed turn: the typed turn runs on; the hand-off never starts."""
    ctrl, _session, runner, tool = call
    tool("ask_hermes", "c1", request="research e-bikes")
    tool("cancel_hermes", "c2")
    assert runner.withdrawn == ["research e-bikes"] and runner.interrupts == 0
    assert not ctrl.consult_active and not ctrl.owns_turn("research e-bikes")
    tool("ask_hermes", "c3", request="what's the weather")  # free for the next task at once
    assert runner.submitted[-1] == "what's the weather"


def test_an_answer_the_ended_session_cannot_say_goes_back_to_the_surface(call):
    ctrl, session, _runner, tool = call
    tool("ask_hermes", "c1", request="list the files here")
    session.speak_verbatim = lambda text: False  # the call ended while Hermes worked
    assert not ctrl.on_turn_complete("list the files here", "Two files.")  # the surface delivers it
