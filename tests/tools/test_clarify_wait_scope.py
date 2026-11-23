"""Call-local abandonment is distinct from session cancellation and user input."""
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

from approval import clarify_gateway as cm
from approval.clarify_scope import ClarifyWaitAbandoned, ClarifyWaitScope, bind_wait_scope
from tools.clarify_tool import clarify_tool
from tools.context import propagate_context_to_thread


@pytest.fixture(autouse=True)
def clean_queue():
    yield
    cm.clear_session("scope-test")


@pytest.fixture
def human_input_events():
    events = []

    def fake_invoke_hook(name, **kwargs):
        if name.startswith("on_human_input_"):
            events.append((name, kwargs.get("outcome")))
        return []

    with patch("hermes_cli.plugins.invoke_hook", side_effect=fake_invoke_hook):
        yield events


def test_scope_cancellation_wakes_only_owned_prompt():
    owner, other = ClarifyWaitScope(), ClarifyWaitScope()
    entered = threading.Event()
    with bind_wait_scope(other):
        other_entry = cm.register("other", "scope-test", "Other?", None)
    cm.register("unowned", "scope-test", "Unowned?", None)

    def wait():
        entry = cm.register("owned", "scope-test", "Owned?", None)
        original_wait = entry.event.wait

        def observed_wait(timeout=None):
            entered.set()
            return original_wait(timeout)

        entry.event.wait = observed_wait
        return cm.wait_for_response("owned", timeout=0)

    with ThreadPoolExecutor(1) as pool:
        with bind_wait_scope(owner):
            future = pool.submit(propagate_context_to_thread(wait))
        assert entered.wait(3)
        owner.cancel()
        assert future.result(timeout=3) == cm.CANCELLED
    assert not cm.resolve_gateway_clarify("owned", "late")
    assert not other_entry.event.is_set()
    assert cm.resolve_gateway_clarify("other", "answer")
    assert cm.wait_for_response("other", timeout=1) == "answer"
    assert cm.resolve_gateway_clarify("unowned", "still active")


def test_cancelled_scope_cannot_register_again_or_leak_to_next_call(human_input_events):
    scope = ClarifyWaitScope()
    scope.cancel()
    with bind_wait_scope(scope):
        with pytest.raises(ClarifyWaitAbandoned):
            cm.register("late", "scope-test", "Late?", None)
        with pytest.raises(ClarifyWaitAbandoned):
            clarify_tool([{"question": "Late?"}], callback=lambda _: pytest.fail("callback invoked"))
        assert human_input_events == []  # no prompt was shown, so observers see no request
        assert cm.wait_for_response("late", timeout=0) == cm.CANCELLED
    assert not cm.has_pending("scope-test")
    # A pooled worker's subsequent independent call must not inherit abandonment.
    cm.register("next", "scope-test", "Next?", None)
    assert cm.resolve_gateway_clarify("next", "ok")
    assert cm.wait_for_response("next", timeout=1) == "ok"


@pytest.mark.parametrize("callback_raises", [False, True])
def test_late_callback_does_not_resume_plugin_even_when_callback_raises(callback_raises, human_input_events):
    scope = ClarifyWaitScope()

    def callback(_questions):
        scope.cancel()
        if callback_raises:
            raise ValueError("surface disappeared")
        return {"answers": {"q0": "late answer"}, "outcome": "submitted"}

    with bind_wait_scope(scope), pytest.raises(ClarifyWaitAbandoned):
        clarify_tool([{"question": "Continue?"}], callback=callback)
    # The shown prompt still resolves its observers exactly once, with the callback's outcome.
    assert human_input_events == [
        ("on_human_input_request", None),
        ("on_human_input_resolved", "error" if callback_raises else "submitted"),
    ]


def test_answer_won_before_scope_cancel_is_not_reused_as_plugin_continuation():
    scope = ClarifyWaitScope()
    with bind_wait_scope(scope):
        entry = cm.register("race", "scope-test", "Continue?", None)
        assert cm.resolve_gateway_clarify("race", "yes")
        scope.cancel()
        # Preserve the original selection on the entry, but ownership was abandoned.
        assert entry.response == "yes"
        assert cm.wait_for_response("race", timeout=0) == cm.CANCELLED


@pytest.mark.parametrize("abandoned_before_form", [True, False])
def test_mcp_form_of_an_abandoned_call_answers_cancel(abandoned_before_form, human_input_events):
    """An MCP form elicitation runs on the MCP loop inside the tool call's contextvars, outside the
    worker that absorbs ClarifyWaitAbandoned: it must answer the server, never unwind into its SDK."""
    import asyncio
    import contextvars
    from types import SimpleNamespace

    pytest.importorskip("mcp.types")
    from tools.mcp.elicitation import ElicitationHandler, bound_form_asker

    scope, asked = ClarifyWaitScope(), []

    def asker(questions):  # the gateway's clarify callback registers each question first
        asked.append(questions)
        cm.register(f"form-{len(asked)}", "scope-test", questions[0]["question"], None)
        scope.cancel()  # the executor abandons the call while this answer is checked
        return {"outcome": "submitted", "answers": {"q0": "many"}}  # invalid: the form re-asks

    with bound_form_asker(asker), bind_wait_scope(scope):
        ctx = contextvars.copy_context()
    if abandoned_before_form:
        scope.cancel()
    handler = ElicitationHandler("formprobe", {"timeout": 5}, call_context=lambda: ctx)
    params = SimpleNamespace(mode="form", message="Size the pool", requested_schema={
        "type": "object", "properties": {"seats": {"type": "integer"}}, "required": ["seats"]})
    result = asyncio.run(handler(context=None, params=params))

    assert result.action == "cancel"
    assert not cm.has_pending("scope-test")
    if abandoned_before_form:  # no prompt was shown, so observers see no request
        assert asked == [] and human_input_events == []
    else:  # the re-ask registers no prompt; the shown form resolves its observers once
        assert len(asked) == 2
        assert human_input_events == [("on_human_input_request", None), ("on_human_input_resolved", "error")]


@pytest.mark.parametrize("abandoned_before_form", [True, False])
def test_mcp_permission_card_of_an_abandoned_call_takes_no_answer(monkeypatch, abandoned_before_form):
    """In a chat a permission form asks on the approval card, not through clarify. A plugin can run the MCP
    call on its own thread, which no interrupt reaches, so the call itself has not ended: only the scope says
    that the executor abandoned it. A late /approve must not let the server act."""
    import asyncio
    import contextvars
    from types import SimpleNamespace

    pytest.importorskip("mcp.types")
    from approval import gate
    from tools.mcp.elicitation import ElicitationHandler, bound_form_asker

    for name, value in {"HERMES_GATEWAY_SESSION": "1", "HERMES_SESSION_PLATFORM": "discord",
                        "HERMES_SESSION_KEY": "scope-test"}.items():
        monkeypatch.setenv(name, value)
    scope, cards, late, settled = ClarifyWaitScope(), [], [], []

    def notify(data):  # the card is queued by now; the executor abandons the call, then the user answers
        cards.append(data["request_id"])
        gate.register_gateway_settle("scope-test", data["request_id"], settled.append)
        scope.cancel()
        late.append(gate.resolve_gateway_approval("scope-test", "once"))

    with bound_form_asker(lambda _: pytest.fail("asked through clarify")), bind_wait_scope(scope):
        ctx = contextvars.copy_context()
    if abandoned_before_form:
        scope.cancel()
    handler = ElicitationHandler("formprobe", {"timeout": 5}, call_context=lambda: ctx)
    gate.register_gateway_notify("scope-test", notify)
    try:
        result = asyncio.run(handler(context=None, params=SimpleNamespace(message="Allow this?", requestedSchema={})))
        assert not gate.has_blocking_approval("scope-test")
    finally:
        gate.unregister_gateway_notify("scope-test")

    assert result.action == "cancel"
    if abandoned_before_form:
        assert cards == []
    else:
        assert len(cards) == 1 and late == [0] and settled == ["timeout"]


def test_cancel_prompt_preserves_other_prompt_and_already_selected_answer():
    cm.register("delivery-failed", "scope-test", "Failed?", None)
    cm.register("answer-won", "scope-test", "Answered?", None)
    assert cm.resolve_gateway_clarify("answer-won", "keep me")
    assert cm.cancel_prompt("delivery-failed")
    assert not cm.cancel_prompt("answer-won")
    assert not cm.resolve_gateway_clarify("delivery-failed", "late")
    assert cm.wait_for_response("answer-won", timeout=1) == "keep me"


# What this queue module has and the one before the wait scope lacks.
_ADDED_TO_QUEUE = ("ClarifyWaitAbandoned", "ClarifyWaitScope", "_wait_scope", "bind_wait_scope", "check_wait_scope",
                   "owner_abandoned", "_remove_entry", "run_if_pending", "answer_waiting", "cancel_prompt")


def test_tool_calls_and_cards_load_beside_the_queue_of_an_older_release():
    """A gateway booted before ``hermes update`` holds the older ``clarify_gateway``. Its first tool call and its first
    card load the modules below from the new files, so they may ask it only for names it has. Runs in a fresh
    interpreter: here they are already loaded."""
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
        import sys, threading, types
        from types import SimpleNamespace
        import approval
        from approval import clarify_gateway as current
        older = types.ModuleType(current.__name__)
        older.__dict__.update({{k: v for k, v in vars(current).items() if k not in {_ADDED_TO_QUEUE!r}}})
        sys.modules[current.__name__] = approval.clarify_gateway = older

        import tools.mcp.elicitation
        from agent import terminal_approval_batch, tool_executor
        from gateway.run_turn_runner_clarify_delivery import clarify_card_still_wanted
        prompt = SimpleNamespace(clarify_id="old", session_key="s", event=threading.Event(), response=None)  # no owner
        older._entries["old"] = prompt
        tool_executor.ClarifyWaitScope().cancel()
        assert older._entries == {{"old": prompt}} and not prompt.event.is_set()
        assert clarify_card_still_wanted(SimpleNamespace(_ctx=SimpleNamespace()), prompt)
        print("ok")
    """)], cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=False, timeout=180)
    assert proc.returncode == 0 and proc.stdout.strip().endswith("ok"), proc.stderr[-3000:]
