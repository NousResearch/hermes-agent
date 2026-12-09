"""browser_exec on a canonical API turn asks only when a client watches its prompts (#157913).

The canonical TurnRunner registers an approval notifier for every turn, so a plain (non-streaming) request
looked like a client that can answer: browser_exec parked a prompt nobody sees and failed at the approval
timeout. Streaming chat completions and /v1/runs watch the admission's prompts through observe_api_controls.
"""
import contextvars
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from gateway.session_api_turn import admit_api_turn, observe_api_controls
from gateway.session_context import clear_session_vars, set_session_vars
from tests.gateway.session_claims import claim


@pytest.fixture
def gate(monkeypatch):
    """Manual approvals in a gateway process; ``asked`` records each prompt the gate would show."""
    from approval import gate as A
    from approval import context as approval_context

    monkeypatch.setenv("HERMES_EXEC_ASK", "1")  # start_gateway() sets it process-wide
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(A, "_YOLO_MODE_FROZEN", False)
    asked = []
    monkeypatch.setattr(A, "_human_decision", lambda gate, **kw: asked.append(kw["pattern_key"]) or
                        {"approved": False, "message": "denied"})
    return asked


async def _run_api_turn(api, owner, watched, run):
    """Admit a plain API turn and execute it through the real ingress and TurnRunner approval lane; ``watched``
    observes its prompts the way a streaming chat completion or a /v1/runs request does, and ``"disconnected"``
    is a streaming client that subscribed and went away before the turn ran (its turn keeps running)."""
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_ingress import execute_admission
    from gateway.session_results import execution_result
    from gateway.turn_context import TurnContext

    admitted = admit_api_turn(api, session_id="browser-exec", user_message="hi", conversation_history=[])
    _, ref, row = admitted
    route = owner.sessions[ref.session_id].route

    async def handle(event):
        turn = TurnRunner(SimpleNamespace(session_authority=None, _consume_pending_native_image_paths=lambda key: []),
                          TurnContext(message="hi", session_id=ref.session_id, session_key=route,
                                      source=SimpleNamespace(user_id="u", user_name="U", is_bot=False)))
        tokens = set_session_vars(platform="api_server", session_key=route)
        try:
            turn._run_conversation_with_approval(SimpleNamespace(run_conversation=lambda m, **kw: run(route)),
                                                 [], None, None, None)
        finally:
            clear_session_vars(tokens)
        execution_result.get()["result"] = {"final_response": "ok"}
        return "ok"

    owner.runner._handle_message = handle
    if watched == "disconnected":
        with observe_api_controls(admitted, lambda *a: None):
            pass
    with observe_api_controls(admitted, lambda *a: None) if watched is True else nullcontext():
        assert await execute_admission(owner, ref, claim(owner, ref, row)) == "ok"
    return route


@pytest.mark.asyncio
@pytest.mark.parametrize("watched", [False, True, "disconnected"])
async def test_browser_exec_asks_only_when_the_api_client_watches_prompts(api, owner, gate, watched):
    """A client that watched the turn's prompts stays its approver after a disconnect, as for terminal() and
    execute_code: an exact retry rejoins and replays the parked prompt."""
    from approval import gate as A
    from approval import notify_lease as approval_notify_lease

    seen = {}

    def run(route):
        seen["result"] = A.check_browser_exec_guard(lambda: "print(1)")
        seen["had_client"] = approval_notify_lease.acquire(route).had_client
        return {"final_response": "ok"}

    await _run_api_turn(api, owner, watched, run)
    asked = bool(watched)
    assert (gate == ["browser_exec"]) is asked
    assert seen["result"]["approved"] is not asked
    assert seen["had_client"] is asked


@pytest.mark.asyncio
async def test_a_streaming_request_is_watched_from_its_commit(api, owner, monkeypatch):
    """A drain already running the session executes a committed admission before its stream subscribes (an
    image request still awaits its media release then): the request's prompts must count as watched from the
    commit, or browser_exec runs unasked in between."""
    from gateway import session_api_turn as S

    seen = []

    def drain_runs_it_now(admitted, *args, **kwargs):
        token = S.api_execution.set(admitted[2])  # the drain runs this admission before the stream subscribes
        try:
            seen.append(S.api_turn_unwatched())
        finally:
            S.api_execution.reset(token)
        raise RuntimeError("stop")

    async def plain_observe(admitted, **kwargs):
        drain_runs_it_now(admitted)

    monkeypatch.setattr(S, "observe_api_controls", drain_runs_it_now)
    monkeypatch.setattr(S, "observe_api_turn", plain_observe)
    with pytest.raises(RuntimeError, match="stop"):
        await S.run_api_turn(api, session_id="streamed", user_message="hi", conversation_history=[],
                             approval_notify_callback=lambda data: None, approval_session_key="chatcmpl-1")
    with pytest.raises(RuntimeError, match="stop"):
        await S.run_api_turn(api, session_id="plain", user_message="hi", conversation_history=[])
    assert seen == [False, True]


@pytest.mark.asyncio
async def test_a_v1_run_is_watched_from_its_commit(api, owner):
    """/v1/runs admits, then observes the prompts from the run's own task: watched from the commit too."""
    from gateway import session_api_turn as S
    from gateway.platforms import api_server_runs

    launch = SimpleNamespace(request_profile=None, user_message="hi", conversation_history=[], turn_author=None,
                             walked_from=None, agent_kwargs={}, admission=None)
    api._run_owners["run_1"] = "0" * 64
    assert await api_server_runs._admit_run_to_authority(api, launch, "run_1", False, False, None, None,
                                                         lambda *a, **k: None) is None
    token = S.api_execution.set(launch.admission[2])
    try:
        assert not S.api_turn_unwatched()
    finally:
        S.api_execution.reset(token)


@pytest.mark.asyncio
async def test_a_watched_request_cancelled_while_queued_drops_its_mark(api, owner):
    """A queued admission cancelled before it runs (a /v1/runs Stop, prompt.cancel) never reaches the execution
    end that forgets the mark, and its observer may be gone or never attached: the cancel settles it."""
    from gateway import session_api_turn as S
    from gateway.platforms import api_server_authority_runs, api_server_runs

    launch = SimpleNamespace(request_profile=None, user_message="hi", conversation_history=[], turn_author=None,
                             walked_from=None, agent_kwargs={}, admission=None)
    api._run_owners["run_1"] = "0" * 64
    owner._schedule = lambda ref: None  # no drain: the row stays queued until the Stop
    assert await api_server_runs._admit_run_to_authority(api, launch, "run_1", False, False, None, None,
                                                         lambda *a, **k: None) is None
    admission_id = launch.admission[2]["admission_id"]
    assert admission_id in S._watched_admissions
    await api_server_authority_runs.stop_run(api, "run_1")
    assert admission_id not in S._watched_admissions


@pytest.mark.asyncio
@pytest.mark.parametrize("watched", [False, True, "disconnected"])
@pytest.mark.parametrize("successor", [False, True])
async def test_a_background_child_keeps_its_parents_answer(api, owner, gate, watched, successor):
    """The parent's client stops watching when its turn ends; the child keeps its lease's answer: a watched
    parent's child is asked through a later turn's notifier or refused, a plain parent's child runs unasked."""
    from approval import gate as A
    from approval import notify_lease as approval_notify_lease

    child = {}

    def run(route):
        child["lease"] = approval_notify_lease.acquire(route)
        child["context"] = contextvars.copy_context()
        return {"final_response": "ok"}

    route = await _run_api_turn(api, owner, watched, run)
    watched = bool(watched)
    from gateway.session_api_turn import api_turn_unwatched
    assert child["context"].run(api_turn_unwatched)  # the parent's client stopped watching with its turn
    if successor:
        A.register_gateway_notify(route, lambda data: None)
    try:
        result = child["context"].run(approval_notify_lease.run, child["lease"],
                                      lambda: A.check_browser_exec_guard(lambda: "print(1)"))
    finally:
        A.unregister_gateway_notify(route)
    assert result["approved"] is not watched
    assert gate == (["browser_exec"] if watched and successor else [])
    assert not watched or successor or "no approval channel" in result["message"]
