"""POST /v1/runs ``if_busy`` and POST /v1/runs/{id}/cancel against a session whose turn is running."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from agent.interrupt_control import InterruptControlMixin
from gateway.config import GatewayConfig
from gateway.session import SessionStore
from gateway.session_authority import initialize_session_authority
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import async_wait_until
from tests.gateway.test_api_unknown_resolution import _AUTH_HEADERS, _adapter, _runs_client


class Agent(InterruptControlMixin):
    def __init__(self):
        self._pending_steer = None
        self._interrupt_requested = False

    def interrupt(self, *args, **kwargs):
        self._interrupt_requested = True
        return True

    hard_interrupt = interrupt


async def _busy_session(tmp_path, monkeypatch):
    """A gateway whose first run on ``api-session`` holds the turn until ``release`` is set."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    db = storage_handle(tmp_path)
    agent, adopted, release = Agent(), asyncio.Event(), threading.Event()
    seen = {"texts": [], "steers": []}

    async def answer(event):
        from gateway.session_results import execution_result
        authority = runner.session_authority
        seen["texts"].append(event.text)
        if len(seen["texts"]) == 1:
            sid = next(iter(authority.sessions))
            generation = authority._handle(
                SimpleNamespace(profile_id=authority.profile_id, session_id=sid)).execution_generation
            await asyncio.to_thread(authority.adopt_agent, sid, generation, agent)
            adopted.set()
            await asyncio.to_thread(release.wait, 10)
            seen["steers"].append(agent._drain_pending_steer())
            if seen.get("head_raises"):
                raise RuntimeError("the head turn failed")
        result = {"final_response": "ACK_" + event.text, "messages": []}
        if agent._interrupt_requested and len(seen["texts"]) == 1:
            result = {"final_response": "", "interrupted": True, "completed": False, "messages": []}
        execution_result.get()["result"] = result
        return result["final_response"]

    runner = SimpleNamespace(session_store=store, _draining=False, _handle_message=answer,
                             _cached_agent_for=lambda route: agent, persistence=db)
    await initialize_session_authority(runner, profile_id="default", instance_id="api-if-busy")
    adapter = _adapter(runner, db)
    runner._adapter_for_source = lambda source: adapter
    client = _runs_client(adapter)
    await client.start_server()
    head = await client.post("/v1/runs", json={"input": "long task", "session_id": "api-session"},
                             headers=_AUTH_HEADERS)
    assert head.status == 202, await head.text()
    await asyncio.wait_for(adopted.wait(), 5)

    async def close():
        release.set()
        for task in list(adapter._active_run_tasks.values()):
            task.cancel()
        await client.close()
        adapter._response_store.close()
        adapter._run_idempotency_store.close()
        db.close()
        store.close_all_db_handles()

    return SimpleNamespace(client=client, adapter=adapter, agent=agent, release=release, seen=seen, db=db,
                           head_id=(await head.json())["run_id"], close=close, runner=runner)


async def _post(env, if_busy, text, extra=None, **headers):
    body = {"input": text, "session_id": "api-session", **(extra or {})}
    if if_busy is not None:
        body["if_busy"] = if_busy
    response = await env.client.post("/v1/runs", json=body, headers=_AUTH_HEADERS | headers)
    assert response.status != 500, await response.text()
    return response.status, await response.json()


async def _status(env, run_id, until):
    async def polled():
        current = await (await env.client.get(f"/v1/runs/{run_id}", headers=_AUTH_HEADERS)).json()
        return current if current["status"] in until else None
    return await async_wait_until(polled, timeout=10, what=f"run {run_id} reaching {sorted(until)}")


@pytest.mark.asyncio
async def test_if_busy_names_its_delivery_and_a_queued_run_can_be_withdrawn(tmp_path, monkeypatch):
    env = await _busy_session(tmp_path, monkeypatch)
    try:
        status, plain = await _post(env, None, "no policy")
        assert status == 202 and "delivery" not in plain, "an absent if_busy keeps today's 202 body"
        status, queued = await _post(env, "queue", "wait your turn")
        assert (status, queued["delivery"]) == (202, "queued")
        assert (await _status(env, queued["run_id"], {"queued"}))["status"] == "queued"

        cancel = await env.client.post(f"/v1/runs/{queued['run_id']}/cancel", headers=_AUTH_HEADERS)
        assert cancel.status == 200, await cancel.text()
        assert (await cancel.json())["status"] == "cancelled"
        again = await env.client.post(f"/v1/runs/{queued['run_id']}/cancel", headers=_AUTH_HEADERS)
        running = await env.client.post(f"/v1/runs/{env.head_id}/cancel", headers=_AUTH_HEADERS)
        for refused in (again, running):
            assert refused.status == 409
            assert (await refused.json())["error"]["code"] == "run_not_cancellable"

        status, steered = await _post(env, "steer", "also update the docs")
        assert (status, steered["delivery"]) == (202, "steered")
        env.release.set()
        assert (await _status(env, env.head_id, {"completed"}))["status"] == "completed"
        assert (await _status(env, steered["run_id"], {"completed"}))["status"] == "completed"
        await _status(env, plain["run_id"], {"completed"})
        assert env.seen["steers"] == ["also update the docs"], "the steer reached the running turn"
        assert "wait your turn" not in env.seen["texts"], "a withdrawn run never executes"
        assert "also update the docs" not in env.seen["texts"], "a steered run is not also its own turn"
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_if_busy_interrupt_stops_the_running_turn_and_runs_next(tmp_path, monkeypatch):
    env = await _busy_session(tmp_path, monkeypatch)
    try:
        status, bad = await _post(env, "drop", "x")
        assert status == 400 and bad["error"]["code"] == "invalid_if_busy"
        status, taken = await _post(env, "interrupt", "do this instead", **{"Idempotency-Key": "k1"})
        assert (status, taken["delivery"]) == (202, "interrupted")
        assert env.agent._interrupt_requested
        status, replay = await _post(env, "interrupt", "do this instead", **{"Idempotency-Key": "k1"})
        assert (status, replay["run_id"], replay["delivery"]) == (202, taken["run_id"], "interrupted")
        status, conflict = await _post(env, "queue", "do this instead", **{"Idempotency-Key": "k1"})
        assert status == 409 and conflict["error"]["code"] == "idempotency_key_conflict"
        env.release.set()
        assert (await _status(env, env.head_id, {"cancelled", "completed"}))["status"] == "cancelled"
        done = await _status(env, taken["run_id"], {"completed"})
        assert done["status"] == "completed" and done["output"] == "ACK_do this instead"
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_a_failing_steer_write_still_answers_202_and_the_run_runs_once(tmp_path, monkeypatch):
    """The run is committed and launched before its busy policy acts: an error answer then would
    invite an unkeyed resend of work that already runs."""
    env = await _busy_session(tmp_path, monkeypatch)
    try:
        def unwritable(self, **_kwargs):
            raise OSError("disk I/O error")
        monkeypatch.setattr(type(env.db.admissions), "steer", unwritable)
        status, run = await _post(env, "steer", "fold this in")
        assert (status, run["delivery"]) == (202, "queued"), "the run waits in its FIFO place"
        env.release.set()
        assert (await _status(env, run["run_id"], {"completed"}))["output"] == "ACK_fold this in"
        assert env.seen["texts"].count("fold this in") == 1
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_a_steer_carrying_its_own_instructions_keeps_its_own_turn(tmp_path, monkeypatch):
    """A steer hands the running turn the text only: a run whose turn carries settings the running
    turn lacks (here its own instructions) would lose them, so it waits and runs with them."""
    env = await _busy_session(tmp_path, monkeypatch)
    try:
        status, run = await _post(env, "steer", "and answer in French", {"instructions": "Answer in French."})
        assert (status, run["delivery"]) == (202, "queued")
        env.release.set()
        await _status(env, run["run_id"], {"completed"})
        assert env.seen["steers"] == [None], "nothing was folded into the running turn"
        assert "and answer in French" in env.seen["texts"], "the run ran as its own turn"
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_a_steered_run_whose_turn_was_stopped_says_its_text_was_delivered(tmp_path, monkeypatch):
    """The text reached the turn before it was stopped and never runs again: polling must tell that
    apart from a run that never ran, or a client resends it."""
    env = await _busy_session(tmp_path, monkeypatch)
    try:
        status, run = await _post(env, "steer", "also update the docs")
        assert (status, run["delivery"]) == (202, "steered")
        stop = await env.client.post(f"/v1/runs/{env.head_id}/stop", headers=_AUTH_HEADERS)
        assert stop.status == 200, await stop.text()
        env.release.set()
        head = await _status(env, env.head_id, {"cancelled"})
        steered = await _status(env, run["run_id"], {"cancelled"})
        assert env.seen["steers"] == ["also update the docs"]
        assert (steered["delivery"], steered.get("steer_evidence")) == ("steered", "needs_confirmation")
        assert "steer_evidence" not in head, "a run stopped in its own turn carries no transfer evidence"
        assert "also update the docs" not in env.seen["texts"], "a delivered steer is never replayed"
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_a_steer_raced_by_the_end_of_the_running_turn_reports_the_run_started(tmp_path, monkeypatch):
    """The running turn ends and the drain claims this run before the transfer: the refusal must not
    be reported as ``queued`` for a run that is already executing."""
    from gateway.platforms import api_server_run_busy
    env = await _busy_session(tmp_path, monkeypatch)
    real = api_server_run_busy.transfer_to_running

    async def after_the_head_ends(*args, **kwargs):
        env.release.set()
        await async_wait_until(lambda: "late correction" in env.seen["texts"], timeout=10,
                               what="the drain starting the steered run as its own turn")
        return await real(*args, **kwargs)
    monkeypatch.setattr(api_server_run_busy, "transfer_to_running", after_the_head_ends)
    try:
        status, run = await _post(env, "steer", "late correction")
        assert (status, run["delivery"]) == (202, "started")
        assert (await _status(env, run["run_id"], {"completed"}))["output"] == "ACK_late correction"
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_post_commit_steer_failure_still_reports_steered(tmp_path, monkeypatch):
    """If the store commits the transfer and a post-commit step raises, apply_if_busy still
    recognizes the committed transfer and reports delivery='steered', never 'started'."""
    from gateway.platforms import api_server_run_busy
    env = await _busy_session(tmp_path, monkeypatch)
    real = api_server_run_busy.transfer_to_running

    async def commit_then_fail(*args, **kwargs):
        await real(*args, **kwargs)
        raise RuntimeError("post-commit notification failed")

    monkeypatch.setattr(api_server_run_busy, "transfer_to_running", commit_then_fail)
    try:
        status, run = await _post(env, "steer", "after commit error")
        assert (status, run["delivery"]) == (202, "steered")
        env.release.set()
        await _status(env, run["run_id"], {"completed"})
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_concurrent_idempotency_retry_waits_for_if_busy_decision_and_get_survives_eviction(
    tmp_path, monkeypatch
):
    """A concurrent exact Idempotency-Key retry racing apply_if_busy must wait and receive the same
    delivery without acting twice, and GET /v1/runs/{id} must still return delivery after cache eviction."""
    from gateway.platforms import api_server_run_busy
    env = await _busy_session(tmp_path, monkeypatch)
    real = api_server_run_busy.transfer_to_running
    entered = asyncio.Event()
    gate = asyncio.Event()
    calls = 0

    async def gated_transfer(*args, **kwargs):
        nonlocal calls
        calls += 1
        entered.set()
        await gate.wait()
        return await real(*args, **kwargs)

    monkeypatch.setattr(api_server_run_busy, "transfer_to_running", gated_transfer)
    headers = {**_AUTH_HEADERS, "Idempotency-Key": "concurrent-steer-key"}
    payload = {"input": "joined correction", "session_id": "api-session", "if_busy": "steer"}
    try:
        first_task = asyncio.create_task(env.client.post("/v1/runs", json=payload, headers=headers))
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        retry_task = asyncio.create_task(env.client.post("/v1/runs", json=payload, headers=headers))
        await asyncio.sleep(0)
        gate.set()
        first_resp, retry_resp = await asyncio.gather(first_task, retry_task)
        first = await first_resp.json()
        retry = await retry_resp.json()
        assert (first_resp.status, retry_resp.status) == (202, 202)
        assert first["run_id"] == retry["run_id"]
        assert (first["delivery"], retry["delivery"]) == ("steered", "steered")
        assert retry["replayed"] is True and calls == 1

        # Evict in-memory status cache: GET must still hydrate delivery from the durable idempotency store.
        env.adapter._run_statuses.pop(first["run_id"], None)
        polled = await env.client.get(f"/v1/runs/{first['run_id']}", headers=_AUTH_HEADERS)
        assert polled.status == 200
        assert (await polled.json())["delivery"] == "steered"
        env.release.set()
        await _status(env, first["run_id"], {"completed"})
    finally:
        gate.set()
        await env.close()


@pytest.mark.asyncio
async def test_concurrent_idempotency_retry_propagates_admission_refusal_not_phantom_202(
    tmp_path, monkeypatch
):
    """When admission refuses (e.g., runtime_draining) and deletes the idempotency reservation,
    a concurrent exact Idempotency-Key retry waiting on the gate must receive the refusal (503),
    never a phantom 202 for a nonexistent run."""
    from gateway import session_api_turn
    from gateway.platforms import api_server_runs as runs
    from persistence import AuthorityRefusal

    env = await _busy_session(tmp_path, monkeypatch)
    entered = asyncio.Event()
    retry_waiting = asyncio.Event()
    real_replay = runs._replay_or_conflict

    async def refuse_admission(*args, **kwargs):
        entered.set()
        await asyncio.wait_for(retry_waiting.wait(), timeout=5.0)
        raise AuthorityRefusal("runtime_draining")

    async def observe_replay(*args, **kwargs):
        retry_waiting.set()
        return await real_replay(*args, **kwargs)

    monkeypatch.setattr(session_api_turn, "admit_api_turn_async", refuse_admission)
    monkeypatch.setattr(runs, "_replay_or_conflict", observe_replay)
    try:
        def submit():
            return _post(env, "queue", "refused work", **{"Idempotency-Key": "refusal-race-key"})

        first_task = asyncio.create_task(submit())
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        first, retry = await asyncio.gather(first_task, submit())
        assert first[0] == 503 and retry[0] == 503
        assert "run_id" not in retry[1]
    finally:
        retry_waiting.set()
        await env.close()


@pytest.mark.asyncio
async def test_interrupt_when_head_already_completed_in_idle_gap_never_reports_interrupted(
    tmp_path, monkeypatch
):
    """If the running head completes naturally between head selection and authority.interrupt()
    while the session is idle at the same generation, delivery must reflect the durable row
    ('queued'/'started'), never falsely report 'interrupted'."""
    from gateway.platforms import api_server_run_busy

    env = await _busy_session(tmp_path, monkeypatch)
    real_interrupt = api_server_run_busy._interrupt
    held = {}

    async def interrupt_after_head_completes(adapter, auth, ref, row, head, launch):
        # Take the FIFO claim gate (as /compress does) so the live drain cannot claim this run once
        # head settles: the session sits idle at head's generation, the gap under test.
        gate = auth.sessions[ref.session_id].claim_gate
        await gate.acquire()
        held["gate"] = gate  # only once held: the finally must never release an unheld lock
        env.release.set()
        await _status(env, env.head_id, {"completed"})
        return await real_interrupt(adapter, auth, ref, row, head, launch)

    monkeypatch.setattr(api_server_run_busy, "_BUSY_ACTIONS", {
        **api_server_run_busy._BUSY_ACTIONS,
        "interrupt": interrupt_after_head_completes,
    })
    try:
        status, run = await _post(env, "interrupt", "replacement after natural finish",
                                  **{"Idempotency-Key": "idle-gap-interrupt-key"})
        assert status == 202
        assert run["delivery"] == "queued"
        assert env.agent._interrupt_requested is False
        # Exact keyed retry must replay the accurate delivery, never 'interrupted'.
        retry_status, retry = await _post(env, "interrupt", "replacement after natural finish",
                                          **{"Idempotency-Key": "idle-gap-interrupt-key"})
        assert (retry_status, retry["delivery"], retry["replayed"]) == (202, "queued", True)
        # Open the gate and verify the replacement runs cleanly.
        held.pop("gate").release()
        assert (await _status(env, run["run_id"], {"completed"}))["output"] == "ACK_replacement after natural finish"
    finally:
        if "gate" in held:
            held.pop("gate").release()
        await env.close()


def _park_after_the_head_returns(monkeypatch, seam):
    """Hold the head once its execution returned and stored its result, before it settles: at
    the drain's settlement write, or while the turn hands its crash marker over (``executing`` is
    still set there)."""
    from gateway import session_ingress, session_settlement_recovery
    module, name = {"settlement": (session_settlement_recovery, "settle_with_retry"),
                    "marker_handover": (session_ingress, "_hand_over_turn_marker")}[seam]
    real, returned, proceed = getattr(module, name), asyncio.Event(), asyncio.Event()

    async def parked(*args, **kwargs):
        if not returned.is_set():
            returned.set()
            await asyncio.wait_for(proceed.wait(), 10)
        return await real(*args, **kwargs)

    monkeypatch.setattr(module, name, parked)
    return returned, proceed


@pytest.mark.asyncio
@pytest.mark.parametrize("via", ["if_busy_interrupt", "stop", "if_busy_steer"])
@pytest.mark.parametrize("seam", ["settlement", "marker_handover"])
async def test_a_stop_for_a_head_that_already_returned_spares_it_but_not_its_children(
        tmp_path, monkeypatch, seam, via):
    """A head whose execution returned (its result stored, only settlement left) has nothing to stop:
    an if_busy=interrupt then answers 'queued' and POST /stop reports the run as it is, neither
    interrupts the finished agent or marks its answered run stopping. A background review or plugin
    fork it registered can outlive the turn, so the Stop still reaches that child. An if_busy=steer
    then reaches no agent either: the run is answered 'queued' and runs as its own turn."""
    from gateway.platforms import api_server_run_busy

    env = await _busy_session(tmp_path, monkeypatch)
    child = Agent()
    env.agent._active_children = [child]
    returned, proceed = _park_after_the_head_returns(monkeypatch, seam)

    def once_returned(action):
        async def act(adapter, auth, ref, row, head, launch):
            env.release.set()
            await asyncio.wait_for(returned.wait(), 10)
            return await action(adapter, auth, ref, row, head, launch)
        return act

    monkeypatch.setattr(api_server_run_busy, "_BUSY_ACTIONS", {
        name: once_returned(action) for name, action in api_server_run_busy._BUSY_ACTIONS.items()})
    try:
        if via.startswith("if_busy_"):
            status, run = await _post(env, via.removeprefix("if_busy_"), "replacement after return")
            assert (status, run["delivery"]) == (202, "queued")
        else:
            env.release.set()
            await asyncio.wait_for(returned.wait(), 10)
            stop = await env.client.post(f"/v1/runs/{env.head_id}/stop", headers=_AUTH_HEADERS)
            assert stop.status == 200, await stop.text()
            assert (await stop.json())["status"] == "running"
        stopped = via != "if_busy_steer"
        assert (env.agent._interrupt_requested, child._interrupt_requested) == (False, stopped)
        assert env.agent._pending_steer is None
        assert env.head_id not in env.adapter._stopping_run_ids
        proceed.set()
        assert (await _status(env, env.head_id, {"completed", "cancelled"}))["status"] == "completed"
        if via != "stop":
            assert (await _status(env, run["run_id"], {"completed"}))["output"] == "ACK_replacement after return"
    finally:
        proceed.set()
        await env.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("seam", ["settlement", "marker_handover", "raised"])
async def test_a_steer_for_a_head_that_already_returned_reaches_no_agent(tmp_path, monkeypatch, seam):
    """The finished head keeps its adoption until settlement, and an own-agent /v1/runs route may
    already hold the next run's agent: a steer in that gap reaches neither and is refused, so
    the caller sends it as its own run. ``raised``: the head failed (``executing`` cleared, no result
    stored) and its settlement already copied the steer transfers; a queued run steered then must be
    refused (``steer_unavailable``) and run as its own turn, never strand at ``steering``."""
    import threading
    from gateway import session_settlement_recovery
    from gateway.platforms import api_server_run_busy

    env = await _busy_session(tmp_path, monkeypatch)
    authority, next_agent = env.runner.session_authority, Agent()
    # The next run's agent already installed on the route, as own-agent runs do before their claim.
    monkeypatch.setattr(authority, "agent", lambda ref: next_agent)
    monkeypatch.setattr(authority, "_runs_own_agent", lambda ref: True)
    if seam != "raised":
        returned, proceed = _park_after_the_head_returns(monkeypatch, seam)
        try:
            env.release.set()
            await asyncio.wait_for(returned.wait(), 10)
            steer = await env.client.post(f"/v1/runs/{env.head_id}/steer", json={"input": "late note"},
                                          headers=_AUTH_HEADERS)
            assert steer.status == 409, await steer.text()
            assert (env.agent._pending_steer, next_agent._pending_steer) == (None, None)
            proceed.set()
            assert (await _status(env, env.head_id, {"completed"}))["output"] == "ACK_long task"
        finally:
            proceed.set()
            await env.close()
        return
    loop, copied, proceed = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    real_transfers, real_transfer = session_settlement_recovery._transfers, api_server_run_busy.transfer_to_running
    refusals = []

    def parked_after_the_copy(*args):  # the settlement worker thread, once it read the transfers
        transfers = real_transfers(*args)
        loop.call_soon_threadsafe(copied.set)
        assert proceed.wait(10)
        return transfers

    async def spied_transfer(*args, **kwargs):  # the queued-steer path prompt.steer_queued also takes
        try:
            return await real_transfer(*args, **kwargs)
        except Exception as exc:
            refusals.append(getattr(exc, "reason", exc))
            raise

    monkeypatch.setattr(session_settlement_recovery, "_transfers", parked_after_the_copy)
    monkeypatch.setattr(api_server_run_busy, "transfer_to_running", spied_transfer)
    env.seen["head_raises"] = True
    try:
        env.release.set()
        await asyncio.wait_for(copied.wait(), 10)
        status, run = await _post(env, "steer", "steered into a failed turn")
        assert (status, run["delivery"], refusals) == (202, "queued", ["steer_unavailable"])
        assert (env.agent._pending_steer, next_agent._pending_steer) == (None, None)
        proceed.set()
        assert (await _status(env, env.head_id, {"failed", "cancelled", "completed"}))["status"] == "failed"
        assert (await _status(env, run["run_id"], {"completed"}))["output"] == "ACK_steered into a failed turn"
    finally:
        proceed.set()
        await env.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["stop", "steer"])
async def test_a_turn_whose_drain_was_cancelled_mid_worker_still_takes_stop_and_steer(tmp_path, monkeypatch, verb):
    """A drain cancelled while its worker runs clears ``executing`` but stores no result: that turn
    has not returned, so a Stop interrupts and a steer reaches the agent still running it."""
    env = await _busy_session(tmp_path, monkeypatch)
    live = next(iter(env.runner.session_authority.sessions.values()))
    try:
        live.task.cancel()
        await asyncio.wait({live.task}, timeout=5)
        assert live.task.cancelled()
        if verb == "stop":
            stop = await env.client.post(f"/v1/runs/{env.head_id}/stop", headers=_AUTH_HEADERS)
            assert (stop.status, (await stop.json())["status"]) == (200, "stopping")
            assert env.agent._interrupt_requested is True
        else:
            steer = await env.client.post(f"/v1/runs/{env.head_id}/steer", json={"input": "still there?"},
                                          headers=_AUTH_HEADERS)
            assert steer.status == 200, await steer.text()
            assert env.agent._pending_steer == "still there?"
    finally:
        await env.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("via", ["stop", "if_busy_interrupt"])
async def test_a_stop_latched_before_adoption_reports_stopping_though_adoption_consumes_it(
        tmp_path, monkeypatch, via):
    """A Stop for a claim that has not adopted its agent yet is latched; the turn's executor thread can
    adopt (consuming the latch and firing the Stop) right after interrupt releases the stream lock.
    Whether the Stop landed is decided under that lock, so the caller is still told 'stopping'
    ('interrupted' for if_busy) and the run is marked stopping."""
    import threading
    from gateway import run_plugin_injection
    from gateway.platforms import api_server_run_busy

    env = await _busy_session(tmp_path, monkeypatch)
    authority = env.runner.session_authority
    sid = next(iter(authority.sessions))
    generation, agent = authority.adopted.pop(sid)  # the claim is still building its agent
    real_wake, adopted = run_plugin_injection.wake_background_wait, threading.Event()

    def adopt_between_the_lock_and_on_stopped(auth, ref, **kwargs):
        if auth.pending_stops.get(sid) == generation and not adopted.is_set():
            # The executor thread adopts now, as interrupt has just released event_stream.lock.
            threading.Thread(target=lambda: (auth.adopt_agent(sid, generation, agent), adopted.set())).start()
            assert adopted.wait(5)
            assert sid not in auth.pending_stops and sid not in auth.delivered_stops
        return real_wake(auth, ref, **kwargs)

    monkeypatch.setattr(run_plugin_injection, "wake_background_wait", adopt_between_the_lock_and_on_stopped)
    try:
        if via == "stop":
            stop = await env.client.post(f"/v1/runs/{env.head_id}/stop", headers=_AUTH_HEADERS)
            assert (stop.status, (await stop.json())["status"]) == (200, "stopping")
        else:
            status, run = await _post(env, "interrupt", "replacement after the stop")
            assert (status, run["delivery"]) == (202, "interrupted")
        assert adopted.is_set() and agent._interrupt_requested is True
        assert env.head_id in env.adapter._stopping_run_ids
    finally:
        await env.close()
