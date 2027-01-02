"""An answer to one consent request never decides another request the user was not shown (#158917)."""

import threading

import pytest

from approval import gate, gateway_wait
from approval.context import reset_current_session_key, set_current_session_key
from approval.prompt import request_elicitation_consent
from tests.waiting import wait_until

KEY = "elicitation-identity"
QUESTION = "Subscribe to MCP event 'push' from server 'git'?"


@pytest.fixture
def ask(monkeypatch):
    """Raise a consent request on its own thread; ``prompts`` are the cards shown, ``joined`` the requests
    that wait on another one's card instead."""
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK"):
        monkeypatch.setenv(name, "1")
    gate._gateway_queues.clear()
    gate._session_approved.clear()
    prompts, joined, threads = [], [], []
    follow = gateway_wait._await_coalesced_leader
    monkeypatch.setattr(gateway_wait, "_await_coalesced_leader",
                        lambda *args: (joined.append(1), follow(*args))[1])
    gate.register_gateway_notify(KEY, prompts.append)

    def start(description, question=QUESTION, **kwargs):
        answers = []

        def run():
            token = set_current_session_key(KEY)
            try:
                answers.append(request_elicitation_consent(question, description, **kwargs))
            finally:
                reset_current_session_key(token)

        seen = len(prompts) + len(joined)
        thread = threading.Thread(target=run, daemon=True)
        threads.append(thread)
        thread.start()
        wait_until(lambda: len(prompts) + len(joined) > seen, what="the request to be raised")
        return answers

    start.prompts, start.joined = prompts, joined
    yield start
    gate.resolve_gateway_approval(KEY, "deny", resolve_all=True)
    for thread in threads:
        thread.join(10)
    gate.unregister_gateway_notify(KEY)
    gate._gateway_queues.clear()
    gate._session_approved.clear()


@pytest.mark.parametrize("answer", ["session", "always"])
def test_a_wider_answer_to_a_one_call_request_covers_only_that_call(ask, answer):
    first, second = ask("Instructions: summarize"), ask("Instructions: summarize")
    assert len(ask.prompts) == 1 and ask.joined  # the same request twice shows one card at a time

    assert gate.approve_gateway_text_requests(KEY, answer, [ask.prompts[0]["request_id"]]) == ["once"]
    wait_until(lambda: first, what="the answered request")
    assert first == ["accept"]
    wait_until(lambda: len(ask.prompts) == 2 or second, what="the second request")
    assert not second and len(ask.prompts) == 2


@pytest.mark.parametrize("first, second", [
    (("Instructions: summarize", {}), ("Instructions: delete the branch", {})),
    (("same", {}), ("same", {"question": "Subscribe to MCP event 'tag' from server 'git'?"})),
    (("same", {"remember_key": "mcp:git/read"}), ("same", {"remember_key": "mcp:git/write"})),
])
def test_requests_that_differ_in_one_part_each_get_a_card(ask, first, second):
    ask(first[0], **first[1])
    ask(second[0], **second[1])
    assert len(ask.prompts) == 2 and not ask.joined
