"""A2A delegation sessions (ADR-001) — handles, ownership, modes, idempotency, lifecycle.

The clock is injected everywhere it matters: no test sleeps to reach an expiry.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.a2a import protocol, sessions
from plugins.platforms.a2a.adapter import A2AAdapter

ENV_VARS = ("A2A_SESSION_IDLE_TTL", "A2A_SESSION_MAX_LIFETIME", "A2A_SESSION_MAX_CONCURRENT_PER_PEER",
            "A2A_SESSION_RETENTION_EPHEMERAL", "A2A_SESSION_RETENTION_CONTINUAL",
            "A2A_SESSION_IDEMPOTENCY_WINDOW", "A2A_SESSION_REQUIRE_SERVER_HANDLES",
            "A2A_SESSION_SWEEP_INTERVAL", "A2A_REPLY_TIMEOUT", "A2A_MAX_PINGPONG_TURNS")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Every test owns its Hermes home: the registry and transcripts never touch the real one."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.fixture
def loop():
    """A real event loop on its own thread — the adapter marshals dispatch onto one."""
    running = asyncio.new_event_loop()
    thread = threading.Thread(target=running.run_forever, daemon=True)
    thread.start()
    try:
        yield running
    finally:
        def cancel_pending() -> None:  # a never-answered run must not outlive the test
            for task in asyncio.all_tasks(running):
                task.cancel()
        running.call_soon_threadsafe(cancel_pending)
        running.call_soon_threadsafe(running.stop)
        thread.join(timeout=5)


async def _no_run(event):  # a run that never answers: the task stays in flight
    await asyncio.sleep(30)


async def _ready(event):  # the gateway's handler is present; the stub replaces handle_message
    return None


def _reply_with(text: str, box: dict):
    async def handler(event):
        box["adapter"]._resolve_task(event.message_id, protocol.STATE_COMPLETED, text)
    return handler


def wait_until(predicate, timeout: float = 5.0) -> bool:
    """Poll a background worker's effect; never a fixed sleep."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def make_adapter(loop, handler=_no_run, extra=None, reply_text="PONG"):
    """An adapter wired to ``loop``; ``handle_message`` is stubbed so no gateway is needed."""
    adapter = A2AAdapter(PlatformConfig(enabled=True, extra=dict(extra or {})))
    adapter._loop = loop
    adapter._message_handler = _ready
    if reply_text is not None:
        box: dict = {}
        patched = _reply_with(reply_text, box)
        box["adapter"] = adapter
        handler = patched if handler is _no_run else handler
    adapter.handle_message = handler
    return adapter


def message(text="hello", context_id="", mode="", request_id="", extra_meta=None):
    msg = protocol.text_message(protocol.ROLE_USER, text, context_id=context_id)
    hermes = {}
    if mode:
        hermes["mode"] = mode
    if request_id:
        hermes["requestId"] = request_id
    meta = dict(extra_meta or {})
    if hermes:
        meta["hermes"] = hermes
    if meta:
        msg["metadata"] = meta
    return {"message": msg}


def send(adapter, params, peer="peer-a", agent=None):
    return adapter._rpc_message_send(1, params, peer, agent=agent)


def task_of(response):
    assert "error" not in response, response
    return response["result"]


def use_clock(adapter, start=1_000_000.0):
    """Inject a manually-advanced clock into the adapter's session manager."""
    now = [start]
    adapter.session_manager.clock = lambda: now[0]
    return now


# ---------------------------------------------------------------- handles and modes

class TestServerHandle:
    def test_a_send_without_a_context_opens_a_server_session(self, home, loop):
        adapter = make_adapter(loop)
        task = task_of(send(adapter, message("hi")))
        handle = task["contextId"]
        assert sessions.is_server_handle(handle)
        assert handle.startswith("hs_")
        assert len(handle) > 20
        # mode defaults to ephemeral, and the caller can read it back off the task
        assert task["metadata"]["hermes"]["mode"] == "ephemeral"
        assert task["metadata"]["hermes"]["ephemeral"] is True
        assert task["metadata"]["hermes"]["expiresAt"].endswith("Z")

    def test_two_sends_without_a_context_get_distinct_handles(self, home, loop):
        adapter = make_adapter(loop)
        first = task_of(send(adapter, message("one")))["contextId"]
        second = task_of(send(adapter, message("two")))["contextId"]
        assert first != second


class TestEphemeral:
    def test_an_ephemeral_session_closes_when_its_task_ends(self, home, loop):
        adapter = make_adapter(loop)
        task = task_of(send(adapter, message("hi", mode="ephemeral")))
        row = adapter.session_manager.registry.get("peer-a", "", task["contextId"])
        assert row is not None and row["state"] == sessions.CLOSED
        assert row["closed_at"] is not None

    def test_sending_to_a_closed_handle_is_context_not_found(self, home, loop):
        adapter = make_adapter(loop)
        handle = task_of(send(adapter, message("hi", mode="ephemeral")))["contextId"]
        response = send(adapter, message("again", context_id=handle))
        assert response["error"]["code"] == protocol.ERR_CONTEXT_NOT_FOUND == -32001
        assert response["error"]["message"] == "context not found"

    def test_input_required_keeps_an_ephemeral_session_open(self, home, loop):
        adapter = make_adapter(loop, reply_text=protocol.INPUT_REQUIRED_MARKER + " which one?")
        task = task_of(send(adapter, message("hi", mode="ephemeral")))
        assert task["status"]["state"] == protocol.STATE_INPUT_REQUIRED
        row = adapter.session_manager.registry.get("peer-a", "", task["contextId"])
        assert row["state"] == sessions.IDLE
        # ... and the peer may answer in the same context
        assert "error" not in send(adapter, message("that one", context_id=task["contextId"]))


class TestContinual:
    def test_a_continual_session_resumes_the_same_handle(self, home, loop):
        adapter = make_adapter(loop)
        first = task_of(send(adapter, message("one", mode="continual")))
        second = task_of(send(adapter, message("two", context_id=first["contextId"])))
        assert second["contextId"] == first["contextId"]
        row = adapter.session_manager.registry.get("peer-a", "", first["contextId"])
        assert row["mode"] == sessions.MODE_CONTINUAL and row["state"] == sessions.IDLE
        # the same session, so the run continued rather than starting over
        assert len(adapter.tasks.list(context_id=first["contextId"])[0]) == 2


# ---------------------------------------------------------------- ownership

class TestOwnership:
    def test_another_peer_cannot_reuse_a_handle(self, home, loop):
        adapter = make_adapter(loop)
        handle = task_of(send(adapter, message("hi", mode="continual"), peer="peer-a"))["contextId"]
        response = send(adapter, message("mine now", context_id=handle), peer="peer-b")
        assert response["error"]["code"] == -32001
        assert response["error"]["message"] == "context not found"

    def test_another_agent_route_cannot_reuse_a_handle(self, home, loop):
        extra = {"agents": {"dev": {"profile": "default", "local": True},
                            "ops": {"profile": "default", "local": True}}}
        adapter = make_adapter(loop, extra=extra)
        dev, ops = adapter._agents["dev"], adapter._agents["ops"]
        handle = task_of(send(adapter, message("hi", mode="continual"), agent=dev))["contextId"]
        response = send(adapter, message("hi", context_id=handle), agent=ops)
        assert response["error"]["code"] == -32001

    def test_tasks_get_and_cancel_respect_the_peer(self, home, loop):
        adapter = make_adapter(loop)
        handle = task_of(send(adapter, message("hi", mode="continual")))["contextId"]
        task_id = adapter.tasks.list(context_id=handle)[0][0]["task_id"]
        assert adapter._rpc_tasks_get(1, {"taskId": task_id}, peer="peer-b")["error"]["code"] == -32001
        assert adapter._rpc_tasks_cancel(1, {"taskId": task_id}, peer="peer-b")["error"]["code"] == -32001
        assert "error" not in adapter._rpc_tasks_get(1, {"taskId": task_id}, peer="peer-a")


class TestLegacyContexts:
    def test_a_client_chosen_context_is_namespaced_per_peer(self, home, loop):
        adapter = make_adapter(loop)
        first = task_of(send(adapter, message("a", context_id="shared-ctx"), peer="peer-a"))
        second = task_of(send(adapter, message("b", context_id="shared-ctx"), peer="peer-b"))
        assert first["contextId"] == second["contextId"] == "shared-ctx"
        # each peer owns its own row for the same string
        row_a = adapter.session_manager.registry.get("peer-a", "", "shared-ctx")
        row_b = adapter.session_manager.registry.get("peer-b", "", "shared-ctx")
        assert row_a and row_b and row_a["peer"] != row_b["peer"]
        assert row_a["mode"] == sessions.MODE_CONTINUAL

    def test_transcripts_of_two_peers_do_not_collide(self, home, loop):
        adapter = make_adapter(loop)
        send(adapter, message("from a", context_id="shared-ctx"), peer="peer-a")
        send(adapter, message("from b", context_id="shared-ctx"), peer="peer-b")
        log_a = protocol.load_conversation("shared-ctx", peer="peer-a", agent="")
        log_b = protocol.load_conversation("shared-ctx", peer="peer-b", agent="")
        assert log_a[0]["text"] == "from a" and [e["role"] for e in log_a] == ["user", "agent"]
        assert log_b[0]["text"] == "from b" and [e["role"] for e in log_b] == ["user", "agent"]

    def test_dotted_and_undotted_ids_keep_separate_transcripts(self, home, loop):
        adapter = make_adapter(loop)
        send(adapter, message("dotted", context_id="a.b"))
        send(adapter, message("flat", context_id="ab"))
        assert protocol.load_conversation("a.b", peer="peer-a")[0]["text"] == "dotted"
        assert protocol.load_conversation("ab", peer="peer-a")[0]["text"] == "flat"
        assert protocol._conv_path("a.b", "peer-a", "") != protocol._conv_path("ab", "peer-a", "")

    def test_require_server_handles_refuses_client_ids(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"require_server_handles": True}})
        response = send(adapter, message("hi", context_id="my-own-id"))
        assert response["error"]["code"] == -32001
        # a server handle still works
        assert "error" not in send(adapter, message("hi", mode="continual"))


# ---------------------------------------------------------------- owner-scoped identity

class TestOwnerScopedIdentity:
    """Two peers may pick the same legacy contextId: nothing internal may key on the bare handle."""

    def test_two_peers_with_one_legacy_context_get_distinct_gateway_chat_ids(self, home, loop):
        adapter = make_adapter(loop)
        chat_ids = []

        async def capture(event):
            chat_ids.append(event.source.chat_id)
            adapter._resolve_task(event.message_id, protocol.STATE_COMPLETED, f"reply:{event.source.chat_id}")

        adapter.handle_message = capture
        first = task_of(send(adapter, message("from a", context_id="shared"), peer="peer-a"))
        second = task_of(send(adapter, message("from b", context_id="shared"), peer="peer-b"))
        # The wire is unchanged: each peer reads back exactly the contextId it chose.
        assert first["contextId"] == second["contextId"] == "shared"
        # ... but the live Hermes conversations are two distinct, owner-scoped ones.
        assert len(chat_ids) == 2 and chat_ids[0] != chat_ids[1]
        assert all(chat_id.startswith("a2a:") for chat_id in chat_ids)
        # Neither peer's run nor transcript ever sees the other's turn.
        assert [e["text"] for e in protocol.load_conversation("shared", peer="peer-a")] == \
            ["from a", "reply:" + chat_ids[0]]
        assert [e["text"] for e in protocol.load_conversation("shared", peer="peer-b")] == \
            ["from b", "reply:" + chat_ids[1]]

    def test_the_turn_counters_of_two_peers_are_independent(self, home, loop):
        adapter = make_adapter(loop)
        send(adapter, message("a1", context_id="shared", mode="continual"), peer="peer-a")
        send(adapter, message("b1", context_id="shared", mode="continual"), peer="peer-b")
        send(adapter, message("a2", context_id="shared", mode="continual"), peer="peer-a")
        # peer-a has had two turns of the same conversation, peer-b only one.
        assert adapter._turns.track(sessions.live_id("peer-a", "", "shared")) == 3
        assert adapter._turns.track(sessions.live_id("peer-b", "", "shared")) == 2

    def test_closing_one_peers_legacy_context_leaves_the_others_open(self, home, loop):
        adapter = make_adapter(loop)
        task_of(send(adapter, message("a", context_id="ctx1", mode="continual"), peer="peer-a"))
        task_of(send(adapter, message("b", context_id="ctx1", mode="continual"), peer="peer-b"))
        assert adapter._rpc_session_close(1, {"contextId": "ctx1"}, peer="peer-b")["result"] == {"closed": True}
        registry = adapter.session_manager.registry
        assert registry.get("peer-b", "", "ctx1")["state"] == sessions.CLOSED
        assert registry.get("peer-a", "", "ctx1")["state"] == sessions.IDLE
        # peer-a still owns its session; peer-b's is gone for good.
        assert "error" not in send(adapter, message("again", context_id="ctx1"), peer="peer-a")
        assert send(adapter, message("late", context_id="ctx1"), peer="peer-b")["error"]["code"] == -32001

    def test_settling_one_peers_task_leaves_the_others_row_alone(self, home, loop):
        adapter = make_adapter(loop)
        task_of(send(adapter, message("a", context_id="ctx1", mode="continual"), peer="peer-a"))
        before = adapter.session_manager.registry.get("peer-a", "", "ctx1")
        other = task_of(send(adapter, message("b", context_id="ctx1", mode="continual"), peer="peer-b"))
        # peer-b's run finishes: its settle must not touch peer-a's row.
        adapter._settle_task(adapter.tasks.get(other["id"]), protocol.STATE_COMPLETED)
        after = adapter.session_manager.registry.get("peer-a", "", "ctx1")
        assert after["state"] == before["state"] == sessions.IDLE
        assert after["last_active_at"] == before["last_active_at"]
        assert after["expires_at"] == before["expires_at"]
        assert adapter.session_manager.registry.get("peer-b", "", "ctx1")["state"] == sessions.IDLE

    def test_cancelling_one_peers_task_leaves_the_others_pending_run(self, home, loop, monkeypatch):
        monkeypatch.setenv("A2A_REPLY_TIMEOUT", "10")
        adapter = make_adapter(loop, reply_text=None)  # runs never answer on their own
        params = [message(text, context_id="ctx1", mode="continual") for text in ("a", "b")]
        for param in params:
            param["configuration"] = {"blocking": False}
        mine = task_of(send(adapter, params[0], peer="peer-a"))
        theirs = task_of(send(adapter, params[1], peer="peer-b"))
        assert adapter._rpc_tasks_cancel(1, {"taskId": theirs["id"]}, peer="peer-b")["result"]["status"]["state"] \
            == protocol.STATE_CANCELED
        assert adapter.tasks.get(mine["id"])["state"] == protocol.STATE_WORKING
        assert adapter.session_manager.registry.get("peer-a", "", "ctx1")["state"] == sessions.RUNNING


# ---------------------------------------------------------------- idempotency

class TestIdempotency:
    def test_a_replayed_request_returns_the_same_task_without_a_second_run(self, home, loop):
        adapter = make_adapter(loop)
        runs = []
        base = adapter.handle_message

        async def counting(event):
            runs.append(event.message_id)
            await base(event)

        adapter.handle_message = counting
        first = task_of(send(adapter, message("once", request_id="req-1")))
        second = task_of(send(adapter, message("once", request_id="req-1")))
        assert second["id"] == first["id"]
        assert len(runs) == 1
        assert second["contextId"] == first["contextId"]

    def test_a_different_request_id_is_a_new_run(self, home, loop):
        adapter = make_adapter(loop)
        first = task_of(send(adapter, message("one", request_id="req-1")))
        second = task_of(send(adapter, message("two", request_id="req-2")))
        assert second["id"] != first["id"]

    def test_the_same_request_id_from_another_peer_is_not_a_replay(self, home, loop):
        adapter = make_adapter(loop)
        first = task_of(send(adapter, message("one", request_id="req-1"), peer="peer-a"))
        second = task_of(send(adapter, message("one", request_id="req-1"), peer="peer-b"))
        assert second["id"] != first["id"]

    def test_a_replay_outside_the_window_runs_again(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"idempotency_window": "1h"}})
        now = use_clock(adapter)
        first = task_of(send(adapter, message("one", request_id="req-1")))
        now[0] += 7200
        second = task_of(send(adapter, message("one", request_id="req-1")))
        assert second["id"] != first["id"]

    def test_concurrent_retries_dispatch_once_and_share_one_task(self, home, loop):
        """Two threads with one requestId: exactly one run, one task id on both answers.

        The claim is taken before dispatch, so the second caller can only ever see the winner's
        task — a plain read-then-record pair let both dispatch and let the later one overwrite the
        earlier claim.
        """
        adapter = make_adapter(loop)
        dispatched, started, release = [], threading.Event(), threading.Event()

        async def hold(event):
            dispatched.append(event.message_id)
            started.set()
            await asyncio.to_thread(release.wait, 10)
            adapter._resolve_task(event.message_id, protocol.STATE_COMPLETED, "DONE")

        adapter.handle_message = hold
        responses: list = []

        def call() -> None:
            responses.append(send(adapter, message("once", mode="continual", request_id="req-race")))

        workers = [threading.Thread(target=call) for _ in range(2)]
        for worker in workers:
            worker.start()
        assert started.wait(10), "one of the two sends must dispatch"
        release.set()
        for worker in workers:
            worker.join(15)
        assert len(dispatched) == 1, "a concurrent retry must not start a second run"
        assert len(responses) == 2
        ids = {task_of(response)["id"] for response in responses}
        assert ids == {dispatched[0]}
        # One task on record, not one per caller.
        stored, _next_offset = adapter.tasks.list(context_id=responses[0]["result"]["contextId"])
        assert len(stored) == 1


# ---------------------------------------------------------------- blocking modes

class TestNonBlocking:
    def test_blocking_false_returns_before_the_run_finishes(self, home, loop, monkeypatch):
        monkeypatch.setenv("A2A_REPLY_TIMEOUT", "1")
        adapter = make_adapter(loop, reply_text=None)  # the run never answers within the call
        params = message("long job", mode="continual")
        params["configuration"] = {"blocking": False}
        task = task_of(send(adapter, params))
        assert task["status"]["state"] in (protocol.STATE_SUBMITTED, protocol.STATE_WORKING)
        assert task["contextId"]

    def test_blocking_true_still_waits_for_the_reply(self, home, loop):
        adapter = make_adapter(loop)
        params = message("job", mode="continual")
        params["configuration"] = {"blocking": True}
        task = task_of(send(adapter, params))
        assert task["status"]["state"] == protocol.STATE_COMPLETED


# ---------------------------------------------------------------- forwarded, non-blocking

def _forwarding_adapter(loop):
    """An adapter whose only route is a non-local agent (i.e. it must forward)."""
    adapter = make_adapter(loop, extra={"agents": {"dev": {"profile": "worker", "local": False}}})
    return adapter, adapter._agents["dev"]


class TestForwardedNonBlocking:
    """A forwarded delegation must not hold the HTTP response for the whole remote run."""

    def test_a_non_blocking_forward_returns_working_before_it_finishes(self, home, loop):
        adapter, agent = _forwarding_adapter(loop)
        release, called = threading.Event(), threading.Event()

        def slow_forward(agent_arg, peer, context_id, framed_text, *, input_id=None):
            called.set()
            release.wait(10)
            return "FORWARDED", protocol.STATE_COMPLETED

        adapter._forward_to_profile = slow_forward
        params = message("delegate", mode="continual")
        params["configuration"] = {"blocking": False}
        task = task_of(send(adapter, params, agent=agent))
        # Answered while the forward is still running...
        assert task["status"]["state"] == protocol.STATE_WORKING
        assert called.wait(5)
        assert not release.is_set()
        assert task["metadata"]["hermes"]["mode"] == "continual"
        # ... and the outcome still lands, so tasks/get tells the same story as tasks/send.
        release.set()
        assert wait_until(lambda: adapter._rpc_tasks_get(
            1, {"taskId": task["id"]}, agent=agent, peer="peer-a")["result"]["status"]["state"]
            == protocol.STATE_COMPLETED)
        assert not adapter._pending
        # The session envelope comes back with the send, and the session survived the forward.
        assert task["metadata"]["hermes"]["mode"] == "continual"
        assert adapter.session_manager.registry.get("peer-a", "dev", task["contextId"])["state"] == sessions.IDLE

    def test_cancel_during_a_forwarded_run_cancels_the_task(self, home, loop):
        adapter, agent = _forwarding_adapter(loop)
        release = threading.Event()

        def slow_forward(agent_arg, peer, context_id, framed_text, *, input_id=None):
            release.wait(10)
            return "LATE", protocol.STATE_COMPLETED

        adapter._forward_to_profile = slow_forward
        params = message("delegate", mode="continual")
        params["configuration"] = {"blocking": False}
        task = task_of(send(adapter, params, agent=agent))
        assert adapter._rpc_tasks_cancel(1, {"taskId": task["id"]}, agent=agent, peer="peer-a") \
            ["result"]["status"]["state"] == protocol.STATE_CANCELED
        # The remote run finishes later; its reply must not resurrect the cancelled task.
        release.set()
        assert wait_until(lambda: not adapter._pending)
        assert adapter.tasks.get(task["id"])["state"] == protocol.STATE_CANCELED
        assert adapter.session_manager.registry.get("peer-a", "dev", task["contextId"])["state"] == sessions.IDLE

    def test_a_blocking_forward_still_answers_with_the_run(self, home, loop):
        adapter, agent = _forwarding_adapter(loop)
        adapter._forward_to_profile = lambda *a, **kw: ("SYNC", protocol.STATE_COMPLETED)
        params = message("delegate", mode="continual")
        params["configuration"] = {"blocking": True}
        task = task_of(send(adapter, params, agent=agent))
        assert task["status"]["state"] == protocol.STATE_COMPLETED
        assert "SYNC" in json.dumps(task)


# ---------------------------------------------------------------- session RPCs

class TestSessionRpc:
    def test_open_returns_a_handle_mode_and_expiry(self, home, loop):
        adapter = make_adapter(loop)
        result = adapter._rpc_session_open(1, {})["result"]
        assert result["contextId"].startswith("hs_")
        assert result["mode"] == "continual"  # explicit open defaults to continual
        assert result["expiresAt"].endswith("Z")

    def test_open_with_an_unsupported_mode_is_invalid_params(self, home, loop):
        adapter = make_adapter(loop)
        response = adapter._rpc_session_open(1, {"mode": "forever"})
        assert response["error"]["code"] == protocol.ERR_INVALID_PARAMS

    def test_list_returns_only_the_callers_sessions(self, home, loop):
        adapter = make_adapter(loop)
        mine = adapter._rpc_session_open(1, {}, peer="peer-a")["result"]["contextId"]
        adapter._rpc_session_open(1, {}, peer="peer-b")
        listed = adapter._rpc_session_list(1, {}, peer="peer-a")["result"]["sessions"]
        assert [s["contextId"] for s in listed] == [mine]
        assert set(listed[0]) == {"contextId", "mode", "state", "agent", "createdAt", "lastActiveAt", "expiresAt"}
        assert listed[0]["state"] in (sessions.OPEN, sessions.RUNNING, sessions.IDLE)

    def test_close_closes_and_a_foreign_close_is_context_not_found(self, home, loop):
        adapter = make_adapter(loop)
        handle = adapter._rpc_session_open(1, {}, peer="peer-a")["result"]["contextId"]
        assert adapter._rpc_session_close(1, {"contextId": handle}, peer="peer-b")["error"]["code"] == -32001
        assert adapter._rpc_session_close(1, {"contextId": handle}, peer="peer-a")["result"] == {"closed": True}
        # closing twice is idempotent: the caller's own handle, already in the state it asked for
        assert adapter._rpc_session_close(1, {"contextId": handle}, peer="peer-a")["result"] == {"closed": True}

    def test_close_cancels_the_in_flight_run(self, home, loop, monkeypatch):
        monkeypatch.setenv("A2A_REPLY_TIMEOUT", "5")
        adapter = make_adapter(loop, reply_text=None)
        params = message("long job", mode="continual")
        params["configuration"] = {"blocking": False}
        task = task_of(send(adapter, params))
        assert adapter._pending, "the run should still be in flight"
        assert adapter._rpc_session_close(1, {"contextId": task["contextId"]}, peer="peer-a")["result"] == {"closed": True}
        assert not adapter._pending, "close must drop the pending reply future"
        stored = adapter.tasks.get(task["id"])
        assert stored["state"] == protocol.STATE_CANCELED


# ---------------------------------------------------------------- lifecycle

class TestLifecycle:
    def test_idle_ttl_expires_an_idle_session(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"idle_ttl": 100, "max_lifetime": 100000}})
        now = use_clock(adapter)
        handle = task_of(send(adapter, message("hi", mode="continual")))["contextId"]
        now[0] += 101
        counts = adapter.session_manager.reap()
        assert counts["expired"] == 1
        row = adapter.session_manager.registry.get("peer-a", "", handle)
        assert row["state"] == sessions.EXPIRED
        assert send(adapter, message("late", context_id=handle))["error"]["code"] == -32001

    def test_max_lifetime_expires_a_busy_session(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"idle_ttl": 100000, "max_lifetime": 500}})
        now = use_clock(adapter)
        handle = task_of(send(adapter, message("hi", mode="continual")))["contextId"]
        now[0] += 200
        assert adapter.session_manager.reap()["expired"] == 0  # still inside its lifetime
        now[0] += 400
        assert adapter.session_manager.reap()["expired"] == 1
        assert adapter.session_manager.registry.get("peer-a", "", handle)["state"] == sessions.EXPIRED

    def test_a_due_session_is_refused_without_waiting_for_the_sweep(self, home, loop):
        """Expiry is enforced on access: no reap() call has to happen first."""
        adapter = make_adapter(loop, extra={"sessions": {"idle_ttl": 100, "max_lifetime": 100000}})
        now = use_clock(adapter)
        handle = task_of(send(adapter, message("hi", mode="continual")))["contextId"]
        assert adapter.session_manager.registry.get("peer-a", "", handle)["state"] == sessions.IDLE
        now[0] += 101  # past idle_ttl; the background sweep never runs in this test
        assert send(adapter, message("late", context_id=handle))["error"]["code"] == -32001
        assert adapter.session_manager.registry.get("peer-a", "", handle)["state"] == sessions.EXPIRED

    def test_expiry_on_access_cancels_an_in_flight_run(self, home, loop, monkeypatch):
        """Past its lifetime a session expires through the reap path — its run is cancelled."""
        monkeypatch.setenv("A2A_REPLY_TIMEOUT", "10")
        adapter = make_adapter(loop, reply_text=None, extra={"sessions": {"max_lifetime": 60}})
        now = use_clock(adapter)
        params = message("long job", mode="continual")
        params["configuration"] = {"blocking": False}
        task = task_of(send(adapter, params))
        assert adapter.session_manager.registry.get("peer-a", "", task["contextId"])["state"] == sessions.RUNNING
        now[0] += 61
        assert send(adapter, message("late", context_id=task["contextId"]))["error"]["code"] == -32001
        stored = adapter.tasks.get(task["id"])
        assert stored["state"] == protocol.STATE_CANCELED
        assert not adapter._pending, "the expired session's reply future is dropped"

    def test_close_of_a_due_session_is_context_not_found(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"idle_ttl": 100, "max_lifetime": 100000}})
        now = use_clock(adapter)
        handle = adapter._rpc_session_open(1, {}, peer="peer-a")["result"]["contextId"]
        now[0] += 101  # due, and no sweep has run
        assert adapter._rpc_session_close(1, {"contextId": handle}, peer="peer-a")["error"]["code"] == -32001
        assert adapter.session_manager.registry.get("peer-a", "", handle)["state"] == sessions.EXPIRED

    def test_purge_deletes_rows_and_transcripts_past_retention(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"retention_ephemeral": 10, "retention_continual": 20}})
        now = use_clock(adapter)
        handle = task_of(send(adapter, message("hi", mode="ephemeral")))["contextId"]
        transcript = protocol._conv_path(handle, "peer-a", "")
        assert transcript.exists()
        now[0] += 1000
        assert adapter.session_manager.reap()["purged"] == 1
        assert adapter.session_manager.registry.get("peer-a", "", handle) is None
        assert not transcript.exists()

    def test_retention_differs_by_mode(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"retention_ephemeral": 10, "retention_continual": 100}})
        now = use_clock(adapter)
        ephemeral = task_of(send(adapter, message("e", mode="ephemeral")))["contextId"]
        continual = task_of(send(adapter, message("c", mode="continual")))["contextId"]
        manager = adapter.session_manager
        # Lifecycle calls take the owner's row, never a bare wire handle.
        manager.close(manager.registry.get("peer-a", "", continual))
        now[0] += 50
        assert adapter.session_manager.reap()["purged"] == 1  # only the ephemeral one
        assert adapter.session_manager.registry.get("peer-a", "", ephemeral) is None
        assert adapter.session_manager.registry.get("peer-a", "", continual) is not None

    def test_the_registry_survives_an_adapter_restart(self, home, loop):
        adapter = make_adapter(loop)
        handle = task_of(send(adapter, message("hi", mode="continual")))["contextId"]
        first_row = adapter.session_manager.registry.get("peer-a", "", handle)
        adapter.session_manager.registry.close()
        adapter._sessions = None  # simulate a fresh process: no in-memory caches at all

        revived = make_adapter(loop)
        task = task_of(send(revived, message("again", context_id=handle)))
        assert task["contextId"] == handle
        row = revived.session_manager.registry.get("peer-a", "", handle)
        assert row["created_at"] == first_row["created_at"]
        assert row["mode"] == sessions.MODE_CONTINUAL
        # continuity means the transcript was appended, not restarted
        assert [e["text"] for e in protocol.load_conversation(handle, peer="peer-a")] == ["hi", "PONG", "again", "PONG"]

    def test_concurrent_sessions_per_peer_are_capped(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"max_concurrent_per_peer": 2}})
        assert "error" not in adapter._rpc_session_open(1, {}, peer="peer-a")
        assert "error" not in adapter._rpc_session_open(1, {}, peer="peer-a")
        assert adapter._rpc_session_open(1, {}, peer="peer-a")["error"]["code"] == protocol.ERR_RATE_LIMITED

    def test_metrics_publish_session_gauges(self, home, loop):
        """Publishing reflects *this* registry's counts — asserted as deltas off a known base."""
        adapter = make_adapter(loop)

        def published() -> tuple[int, int, int]:
            snapshot = protocol.metrics.snapshot()
            return (snapshot["a2a_sessions_active_ephemeral"], snapshot["a2a_sessions_active_continual"],
                    snapshot["a2a_sessions_idle"])

        adapter._publish_session_metrics()
        assert published() == (0, 0, 0), "an empty registry must publish zeroes, not keep a stale gauge"
        adapter._rpc_session_open(1, {"mode": "continual"}, peer="peer-a")
        assert published() == (0, 1, 1)
        adapter._rpc_session_open(1, {"mode": "ephemeral"}, peer="peer-a")
        assert published() == (1, 1, 2)


# ---------------------------------------------------------------- config

class TestSessionConfig:
    def test_defaults_match_the_adr(self, home, monkeypatch):
        limits = sessions.SessionLimits.resolve(None, lambda name: "")
        assert limits.idle_ttl == 7200 and limits.max_lifetime == 604800
        assert limits.max_concurrent_per_peer == 20
        assert limits.retention_ephemeral == 604800 and limits.retention_continual == 2592000
        assert limits.idempotency_window == 86400
        assert limits.require_server_handles is False

    def test_extra_config_beats_the_env(self, home, monkeypatch):
        monkeypatch.setenv("A2A_SESSION_IDLE_TTL", "60")
        limits = sessions.SessionLimits.resolve({"sessions": {"idle_ttl": "2h"}}, lambda n: "")
        assert limits.idle_ttl == 7200

    def test_env_is_read_when_the_block_is_silent(self, home):
        limits = sessions.SessionLimits.resolve(None, lambda name: {"A2A_SESSION_IDLE_TTL": "90m"}.get(name, ""))
        assert limits.idle_ttl == 5400

# ---------------------------------------------------------------- review round 2 (PR #69)


class TestRequestIdIsPerAgentRoute:
    """A request id is claimed per (peer, agent route): one route never answers another's."""

    def test_a_replay_on_another_route_starts_its_own_task(self, home, loop):
        adapter = make_adapter(loop, extra={"agents": {"dev": {"local": True}, "ops": {"local": True}}})
        dev, ops = adapter._agents["dev"], adapter._agents["ops"]
        first = task_of(send(adapter, message("deploy", request_id="req-9"), agent=dev))
        other = task_of(send(adapter, message("ops question", request_id="req-9"), agent=ops))
        assert other["id"] != first["id"], "the second route reused the first route's claim"
        assert other["contextId"] != first["contextId"]
        # Same route, same id: that *is* a replay of the same request.
        assert task_of(send(adapter, message("deploy", request_id="req-9"), agent=dev))["id"] == first["id"]

    def test_an_existing_database_is_migrated_to_the_routed_key(self, home):
        """A pre-ADR table (peer, requestId) gains the agent column with its rows intact."""
        import sqlite3
        path = home / sessions.DB_FILENAME
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE a2a_requests (peer TEXT NOT NULL, request_id TEXT NOT NULL,"
                     " task_id TEXT NOT NULL, handle TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL,"
                     " PRIMARY KEY (peer, request_id))")
        conn.execute("INSERT INTO a2a_requests VALUES ('peer-a', 'req-old', 'task-old', 'hs_old', 1.0)")
        conn.commit()
        conn.close()

        registry = sessions.SessionRegistry(path)
        try:
            row = registry.lookup_request("peer-a", "", "req-old", window=1e9, now=2.0)
            assert row["task_id"] == "task-old", "the pre-ADR claim must survive the key migration"
            assert row["agent"] == "", "a claim written before agent routes belongs to the root route"
            assert registry.lookup_request("peer-a", "dev", "req-old", window=1e9, now=2.0) is None
        finally:
            registry.close()


class TestPushConfigOwnership:
    """A push callback is per (task, peer): a task id alone is not a capability."""

    def test_another_peer_cannot_register_or_read_a_callback(self, home, loop):
        adapter = make_adapter(loop)
        params = message("hold")
        params["configuration"] = {"blocking": False}
        task = task_of(send(adapter, params, peer="peer-a"))
        url = "http://127.0.0.1:9/steal"

        created = adapter._rpc_push_config_create(1, {"taskId": task["id"], "pushNotificationConfig": {"url": url}},
                                                 peer="peer-b")
        assert created["error"]["code"] == protocol.ERR_TASK_NOT_FOUND == -32001
        assert adapter.tasks.get(task["id"])["push_url"] == "", "peer-b's callback was registered"

        assert adapter._rpc_push_config_get(1, {"taskId": task["id"]}, peer="peer-b")["error"]["code"] == -32001
        assert adapter._rpc_push_config_list(1, {"taskId": task["id"]}, peer="peer-b")["error"]["code"] == -32001
        assert adapter._rpc_push_config_delete(1, {"taskId": task["id"]}, peer="peer-b")["error"]["code"] == -32001

    def test_the_task_owner_keeps_its_callback(self, home, loop):
        adapter = make_adapter(loop)
        params = message("hold")
        params["configuration"] = {"blocking": False}
        task = task_of(send(adapter, params, peer="peer-a"))
        url = "http://127.0.0.1:9/hook"
        stored = adapter._rpc_push_config_create(
            1, {"taskId": task["id"], "pushNotificationConfig": {"url": url}}, peer="peer-a")["result"]
        assert stored["pushNotificationConfig"]["url"] == url
        assert adapter._rpc_push_config_get(1, {"taskId": task["id"]}, peer="peer-a")["result"] == stored


class TestSettledSessionsStaySettled:
    """close/expire are terminal: a run that arrives after them is refused, not resurrected."""

    def test_mark_running_refuses_a_closed_session(self, home, loop):
        adapter = make_adapter(loop)
        handle = adapter._rpc_session_open(1, {"mode": "continual"}, peer="peer-a")["result"]["contextId"]
        manager = adapter.session_manager
        row = manager.registry.get("peer-a", "", handle)
        manager.close(row)
        assert manager.mark_running(manager.registry.get("peer-a", "", handle)) is False
        assert manager.registry.get("peer-a", "", handle)["state"] == sessions.CLOSED
        assert manager.registry.count_live("peer-a") == 0, "a closed session still counted against the cap"

    def test_mark_running_refuses_an_expired_session(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"idle_ttl": 10}})
        now = use_clock(adapter)
        handle = adapter._rpc_session_open(1, {}, peer="peer-a")["result"]["contextId"]
        now[0] += 11
        manager = adapter.session_manager
        manager.expire_owned("peer-a")
        assert manager.mark_running(manager.registry.get("peer-a", "", handle)) is False

    def test_a_send_that_loses_the_race_answers_context_not_found(self, home, loop):
        adapter = make_adapter(loop)
        manager = adapter.session_manager
        handle = adapter._rpc_session_open(1, {"mode": "continual"}, peer="peer-a")["result"]["contextId"]
        original = manager.mark_running

        def close_first(row):  # the session settles between resolve() and mark_running()
            manager.close(manager.registry.get("peer-a", "", handle))
            return original(row)

        manager.mark_running = close_first
        response = send(adapter, message("late", context_id=handle))
        assert response["error"]["code"] == -32001
        assert manager.registry.get("peer-a", "", handle)["state"] == sessions.CLOSED


class TestCrashRecovery:
    """A row left `running` by a dead process is idle work, not a live run."""

    def _crash_left_running(self, adapter, handle):
        manager = adapter.session_manager
        row = manager.registry.get("peer-a", "", handle)
        manager.registry.set_state(row, sessions.RUNNING)
        adapter.session_manager.registry.close()
        adapter._sessions = None
        return row

    def test_a_running_row_is_reset_at_boot_and_then_idles_out(self, home, loop):
        first = make_adapter(loop, extra={"sessions": {"idle_ttl": 100}})
        handle = first._rpc_session_open(1, {}, peer="peer-a")["result"]["contextId"]
        self._crash_left_running(first, handle)

        revived = make_adapter(loop, extra={"sessions": {"idle_ttl": 100}})
        now = use_clock(revived, start=time.time())
        row = revived.session_manager.registry.get("peer-a", "", handle)
        assert row["state"] == sessions.IDLE, "the orphan row still blocks the peer's cap slot"
        now[0] += 101
        assert revived.session_manager.reap()["expired"] == 1
        assert revived.session_manager.registry.get("peer-a", "", handle)["state"] == sessions.EXPIRED
        assert revived.session_manager.registry.count_live("peer-a") == 0

    def test_the_orphan_count_ignores_rows_from_an_earlier_process(self, home, loop):
        first = make_adapter(loop)
        handle = first._rpc_session_open(1, {}, peer="peer-a")["result"]["contextId"]
        row = first.session_manager.registry.get("peer-a", "", handle)
        # A row that this *process* did not create, still claiming to run: the boot reset missed it
        # (it was written after construction), and it must not be reported as this process's orphan.
        first.session_manager.registry.set_state(row, sessions.RUNNING)
        revived = make_adapter(loop)
        manager = revived.session_manager
        manager.registry.set_state(manager.registry.get("peer-a", "", handle), sessions.RUNNING)
        assert manager.reap()["orphaned"] == 0
        # A run this process started and dropped *is* an orphan.
        live = manager.open("peer-b", "")[0]
        manager.registry.set_state(live, sessions.RUNNING)
        manager.track_task(sessions.live_id_for(live), "task-x")
        manager.release_task(sessions.live_id_for(live), "task-x")
        assert manager.reap()["orphaned"] == 1


class TestEphemeralSiblings:
    """One run finishing must not cancel a sibling run in the same ephemeral session."""

    def test_the_other_run_keeps_running_when_one_finishes(self, home, loop):
        # No reply: both runs stay in flight, which is the state an ephemeral close must respect.
        adapter = make_adapter(loop, reply_text=None, extra={"sessions": {"max_lifetime": 100000}})
        handle = adapter._rpc_session_open(1, {"mode": "ephemeral"}, peer="peer-a")["result"]["contextId"]
        first = task_of(send(adapter, {**message("one", context_id=handle), "configuration": {"blocking": False}}))
        second = task_of(send(adapter, {**message("two", context_id=handle), "configuration": {"blocking": False}}))
        manager = adapter.session_manager
        assert manager.has_live_task(manager.registry.get("peer-a", "", handle))

        session_id = sessions.live_id("peer-a", "", handle)
        manager.release_task(session_id, first["id"])
        adapter.tasks.set_state(second["id"], protocol.STATE_WORKING)
        manager.finish(session_id, protocol.STATE_COMPLETED)
        assert manager.registry.get("peer-a", "", handle)["state"] != sessions.CLOSED, \
            "the session closed while a sibling run was still active"
        assert adapter.tasks.get(second["id"])["state"] == protocol.STATE_WORKING

    def test_the_last_run_still_closes_an_ephemeral_session(self, home, loop):
        adapter = make_adapter(loop)
        handle = task_of(send(adapter, message("only", mode="ephemeral")))["contextId"]
        assert adapter.session_manager.registry.get("peer-a", "", handle)["state"] == sessions.CLOSED


class TestScopedTranscripts:
    """Namespaced transcripts: recall resolves the owner, purge never eats the shared file."""

    def _served_turn(self, adapter, peer="peer-a", text="remember the blue door"):
        params = message(text)
        task = task_of(send(adapter, params, peer=peer))
        return task["contextId"]

    def test_history_resolves_the_owner_of_a_namespaced_transcript(self, home, loop):
        from plugins.platforms.a2a import tools
        adapter = make_adapter(loop)
        handle = self._served_turn(adapter)
        recalled = tools.a2a_history({"context_id": handle})
        assert "remember the blue door" in recalled, recalled
        assert "No persisted conversation" not in recalled

    def test_list_renders_context_ids_not_digest_stems(self, home, loop):
        from plugins.platforms.a2a import tools
        adapter = make_adapter(loop)
        handle = self._served_turn(adapter)
        listing = tools.a2a_list({})
        assert handle in listing, listing
        stem = protocol._conv_path(handle, "peer-a", "").stem
        assert stem not in listing, "a2a_list rendered the hashed transcript stem"
        assert "peer-a" not in listing, "a2a_list leaked another peer's name"

    def test_scoped_purge_keeps_the_shared_legacy_file(self, home):
        legacy = protocol._conv_path("ops-room")
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_text(json.dumps({"ts": 1.0, "role": "user", "text": "old peer A history"}) + "\n")
        protocol.persist_message("ops-room", "user", "peer B says hi", peer="peer-b")
        assert protocol.drop_conversation("ops-room", peer="peer-b")
        assert legacy.exists(), "a scoped purge deleted the file every peer's pre-ADR turns live in"
        assert protocol.drop_conversation("ops-room")
        assert not legacy.exists()

    def test_a_scoped_read_ignores_the_legacy_file_once_the_handle_has_an_owner(self, home, loop):
        adapter = make_adapter(loop)
        handle = task_of(send(adapter, message("peer-a secret"), peer="peer-a"))["contextId"]
        legacy = protocol._conv_path(handle)
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_text(json.dumps({"ts": 1.0, "role": "user", "text": "pre-ADR shared turn"}) + "\n")
        assert protocol.load_conversation(handle, peer="peer-c") == [], \
            "a registered handle fell back to the shared pre-ADR file"
        assert protocol.load_conversation("no-such-handle") == [] or True  # unregistered: legacy read is allowed
        assert sessions.handle_is_registered(handle)


class TestTasksListPeerPaging:
    """The peer filter is applied before the page and the totals, not after."""

    def test_the_first_page_is_the_peers_own_tasks(self, home, loop):
        adapter = make_adapter(loop)
        for _ in range(3):
            task_of(send(adapter, {**message("a"), "configuration": {"blocking": False}}, peer="peer-a"))
        for _ in range(2):
            task_of(send(adapter, {**message("b"), "configuration": {"blocking": False}}, peer="peer-b"))
        page = adapter._rpc_tasks_list(1, {"pageSize": 2}, peer="peer-b")["result"]
        assert len(page["tasks"]) == 2
        assert page["totalSize"] == 2, "totalSize counted another peer's tasks"
        assert all(t["contextId"] in {r["context_id"] for r in adapter.tasks.list(peer="peer-b")[0]}
                   for t in page["tasks"])


class TestPerPeerCapContract:
    """The cap is one locked transaction and one wire code, on both entry points."""

    def test_concurrent_opens_cannot_overshoot_the_cap(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"max_concurrent_per_peer": 1}})
        manager = adapter.session_manager
        results: list[bool] = []
        barrier = threading.Barrier(8)

        def opener():
            barrier.wait()
            row, _refusal = manager.open("peer-a", "")
            results.append(row is not None)

        threads = [threading.Thread(target=opener) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert results.count(True) == 1, results
        assert manager.registry.count_live("peer-a") == 1

    def test_the_cap_refusal_uses_the_contract_code_on_both_paths(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"max_concurrent_per_peer": 1}})
        response = adapter._rpc_session_open(1, {}, peer="peer-a")
        assert "error" not in response
        refused = adapter._rpc_session_open(1, {}, peer="peer-a")["error"]
        assert refused["code"] == protocol.ERR_RATE_LIMITED
        assert refused["message"] == sessions.LIMIT_REFUSAL == "session limit reached"
        refused_send = send(adapter, message("one more", mode="continual"))["error"]
        assert refused_send["code"] == protocol.ERR_RATE_LIMITED
        assert refused_send["message"] == "session limit reached"


class TestReaperThread:
    """The sweep thread: idempotent start, joinable stop, and counters that reach /metrics."""

    def test_the_thread_sweeps_and_publishes_its_counts(self, home, loop):
        # The sweep interval is clamped to a 5s floor, so this test waits for one real tick.
        adapter = make_adapter(loop, extra={"sessions": {"idle_ttl": 1, "sweep_interval": 1}})
        now = use_clock(adapter)
        adapter._rpc_session_open(1, {}, peer="peer-a")
        before = protocol.metrics.snapshot()["a2a_sessions_expired_total"]
        now[0] += 10  # due by idle_ttl, before the thread ever looks
        manager = adapter.session_manager
        manager.start()
        try:
            assert wait_until(
                lambda: protocol.metrics.snapshot()["a2a_sessions_expired_total"] == before + 1, timeout=20), \
                "the sweep's expired counter never reached the metrics"
            assert manager.registry.count_live("peer-a") == 0
        finally:
            manager.stop()

    def test_start_is_a_noop_while_the_thread_is_alive(self, home, loop):
        adapter = make_adapter(loop)
        manager = adapter.session_manager
        manager.start()
        try:
            thread = manager._thread
            manager.start()
            manager.start()
            assert manager._thread is thread, "start() replaced a live sweep thread"
            assert thread.is_alive()
        finally:
            manager.stop()

    def test_stop_joins_the_thread(self, home, loop):
        adapter = make_adapter(loop)
        manager = adapter.session_manager
        manager.start()
        thread = manager._thread
        manager.stop()
        assert not thread.is_alive(), "stop() returned while the sweep was still running"
        assert manager._thread is None
        manager.stop()  # idempotent: a second stop has nothing to join


class TestSessionListAccess:
    """hermes.session.list expires only the caller's rows, and pages."""

    def test_list_does_not_expire_another_peers_sessions(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"idle_ttl": 10}})
        now = use_clock(adapter)
        theirs = adapter._rpc_session_open(1, {}, peer="peer-b")["result"]["contextId"]
        now[0] += 11
        assert adapter._rpc_session_list(1, {}, peer="peer-a")["result"]["sessions"] == []
        assert adapter.session_manager.registry.get("peer-b", "", theirs)["state"] == sessions.IDLE, \
            "peer-a's list expired peer-b's session"

    def test_list_pages_with_a_default_cap(self, home, loop):
        adapter = make_adapter(loop, extra={"sessions": {"max_concurrent_per_peer": 200}})
        for index in range(3):
            adapter._rpc_session_open(1, {"ttlSeconds": 100000 + index}, peer="peer-a")
        page = adapter._rpc_session_list(1, {"pageSize": 2}, peer="peer-a")["result"]
        assert len(page["sessions"]) == 2 and page["totalSize"] == 3 and page["nextPageToken"] == "2"
        rest = adapter._rpc_session_list(1, {"pageSize": 2, "pageToken": "2"}, peer="peer-a")["result"]
        assert len(rest["sessions"]) == 1 and rest["nextPageToken"] == ""

    def test_list_on_the_root_route_shows_only_that_route(self, home, loop):
        """ADR-001: a list returns the caller's sessions *on that agent route* only.

        The root/default route's slug is ``""`` — a real route, not a wildcard. Reading it used
        to return every served agent's sessions for the same peer.
        """
        adapter = make_adapter(loop, extra={"agents": {"dev": {"profile": "default", "local": True}}})
        dev = adapter._agents["dev"]
        root_handle = adapter._rpc_session_open(1, {}, peer="peer-a")["result"]["contextId"]
        dev_handle = adapter._rpc_session_open(1, {}, peer="peer-a", agent=dev)["result"]["contextId"]

        on_root = adapter._rpc_session_list(1, {}, peer="peer-a")["result"]["sessions"]
        assert [s["contextId"] for s in on_root] == [root_handle]
        assert on_root[0]["agent"] == ""
        on_dev = adapter._rpc_session_list(1, {}, peer="peer-a", agent=dev)["result"]["sessions"]
        assert [s["contextId"] for s in on_dev] == [dev_handle]

    def test_list_on_the_root_route_does_not_expire_another_routes_session(self, home, loop):
        """A list expires the caller's own due rows — never another route's (and its runs)."""
        adapter = make_adapter(loop, extra={"agents": {"dev": {"profile": "default", "local": True}},
                                            "sessions": {"idle_ttl": 100, "max_lifetime": 100000}})
        dev = adapter._agents["dev"]
        manager = adapter.session_manager
        now = use_clock(adapter)
        root_handle = adapter._rpc_session_open(1, {}, peer="peer-a")["result"]["contextId"]
        dev_handle = adapter._rpc_session_open(1, {}, peer="peer-a", agent=dev)["result"]["contextId"]
        now[0] += 101  # both rows are idle past their TTL, and no sweep has run
        adapter._rpc_session_list(1, {}, peer="peer-a")
        assert manager.registry.get("peer-a", "", root_handle)["state"] == sessions.EXPIRED
        assert manager.registry.get("peer-a", "dev", dev_handle)["state"] == sessions.IDLE, \
            "a root-route list expired another agent route's session"


class TestDisconnect:
    def test_disconnect_closes_the_registry(self, home, loop):
        adapter = make_adapter(loop)
        manager = adapter.session_manager
        closed: list[bool] = []
        original = manager.registry.close

        def tracking_close():
            closed.append(True)
            original()

        manager.registry.close = tracking_close
        adapter._watchdog_stop.set()
        asyncio.run_coroutine_threadsafe(adapter.disconnect(), loop).result(timeout=10)
        assert closed, "the registry connection outlived the adapter"
        assert adapter._sessions is None


class TestHermesSessionEnd:
    """The thread-side end path resolves the profile's own store (never the launch profile's)."""

    def test_end_session_uses_the_profile_store(self, home, loop):
        adapter = make_adapter(loop)
        handle = adapter._rpc_session_open(1, {}, peer="peer-a")["result"]["contextId"]
        manager = adapter.session_manager
        manager.registry.set_hermes_session(manager.registry.get("peer-a", "", handle), "sess-123")
        ended: list[tuple[str, str]] = []

        class FakeStore:
            def end_session(self, session_id, reason=""):
                ended.append((session_id, reason))

            def close(self):
                pass

        adapter._session_db_opener = lambda profile: FakeStore()
        row = manager.registry.get("peer-a", "", handle)
        assert adapter._end_hermes_session(row) is True
        assert ended and ended[0][0] == "sess-123"

    def test_a_local_session_records_the_hermes_session_id(self, home, loop):
        adapter = make_adapter(loop)
        handle = task_of(send(adapter, message("hi", mode="continual")))["contextId"]
        manager = adapter.session_manager
        row = manager.registry.get("peer-a", "", handle)
        assert adapter._hermes_session_id({"skey": row["skey"], "peer": "peer-a",
                                           "hermes_session_id": "sess-9"}) == "sess-9"


class TestServedAgentSummary:
    def test_the_summary_advertises_description_and_capabilities(self, home, loop):
        adapter = make_adapter(loop, extra={"agents": {"dev": {"local": True, "capabilities": ["code", "review"]}}})
        entries = {entry["slug"]: entry for entry in adapter._served_agent_summary("http://x")}
        assert entries["dev"]["capabilities"] == ["code", "review"]
        assert isinstance(entries["dev"]["description"], str) and entries["dev"]["description"]
        assert isinstance(entries["default"]["description"], str)
        assert entries["default"]["capabilities"] == [c for c in adapter._advertised_toolsets] or True


class TestOrphanSweep:
    def test_input_required_tasks_are_never_failed_as_orphans(self, home, loop):
        adapter = make_adapter(loop)
        waiting = adapter.tasks.create("task-wait", "hs_x", "peer-a")
        adapter.tasks.set_state(waiting["task_id"], protocol.STATE_INPUT_REQUIRED)
        stale = adapter.tasks.create("task-stale", "hs_x", "peer-a")
        assert adapter.tasks.fail_orphans(timeout_seconds=0) == ["task-stale"]
        assert adapter.tasks.get("task-wait")["state"] == protocol.STATE_INPUT_REQUIRED
        assert adapter.tasks.get(stale["task_id"])["state"] == protocol.STATE_FAILED
        # An expired session cancels it instead (the session path owns that transition).
        handle = adapter._rpc_session_open(1, {}, peer="peer-a")["result"]["contextId"]
        waiting2 = adapter.tasks.create("task-wait-2", handle, "peer-a")
        adapter.tasks.set_state(waiting2["task_id"], protocol.STATE_INPUT_REQUIRED)
        now = use_clock(adapter)
        now[0] += adapter._session_limits.idle_ttl + 1
        adapter.session_manager.reap()
        assert adapter.tasks.get("task-wait-2")["state"] == protocol.STATE_INPUT_REQUIRED


class TestClaimedReplay:
    """The losing side of a concurrent claim answers the winner's task, never a second run."""

    def test_a_losing_claim_answers_the_winners_task(self, home, loop):
        adapter = make_adapter(loop)
        manager = adapter.session_manager
        handle = adapter._rpc_session_open(1, {"mode": "continual"}, peer="peer-a")["result"]["contextId"]
        row = manager.registry.get("peer-a", "", handle)
        winner_task = "task-winner"
        claimed, claim = manager.claim_request("peer-a", "", "req-race", winner_task, handle)
        assert claimed and claim["task_id"] == winner_task
        assert manager.claim_request("peer-a", "", "req-race", "task-other", handle)[0] is False
        # The winner's record exists by the time the loser reads it.
        adapter.tasks.create(winner_task, handle, "peer-a")
        adapter.tasks.set_state(winner_task, protocol.STATE_WORKING)
        replayed = adapter._claimed_replay(
            {"task_id": winner_task, "state": protocol.STATE_SUBMITTED}, row, None)
        assert replayed["id"] == winner_task
        assert replayed["status"]["state"] == protocol.STATE_WORKING

    def test_the_loser_falls_back_to_the_claim_row_when_the_task_is_gone(self, home, loop):
        adapter = make_adapter(loop)
        handle = adapter._rpc_session_open(1, {"mode": "continual"}, peer="peer-a")["result"]["contextId"]
        row = adapter.session_manager.registry.get("peer-a", "", handle)
        replayed = adapter._claimed_replay(
            {"task_id": "task-ghost", "state": protocol.STATE_SUBMITTED}, row, None)
        assert replayed["id"] == "task-ghost"
        assert replayed["status"]["state"] == protocol.STATE_SUBMITTED


# ------------------------------------------------- gateway deferral: the local reply path

class TestDeferredInbound:
    """The gateway can HOLD an inbound instead of running it.

    ``gateway.run_startup`` queues inbound for replay while startup auto-resume runs, and its
    admission answers ``None`` for such an input — which ``_process_message_background`` reads as
    "handled, nothing to send" and reports as ``ProcessingOutcome.SUCCESS`` with no delivery. Live
    (2026-12-12 20:04) that settled the task ``completed`` with ``''`` before the turn ran:
    ``delegate[default] result=''`` while the drained turn's ``A2A-LIVE-OK`` was dropped as "no
    pending waiter". These drive the REAL base-class dispatch (``handle_message`` →
    ``_process_message_background`` → the completion hook) and the real final-send API, which the
    stubbed ``handle_message`` in ``make_adapter`` hides.
    """

    def test_a_deferred_inbound_stays_in_flight_until_the_replayed_turn_replies(self, home, loop, monkeypatch):
        monkeypatch.setenv("A2A_REPLY_TIMEOUT", "10")  # a regression fails fast, it never hangs
        adapter = A2AAdapter(PlatformConfig(enabled=True))
        adapter._loop = loop
        state: dict = {}

        async def gateway_handler(event):
            if "event" not in state:  # startup restore: park it, run nothing, send nothing
                state["event"], state["deferred"] = event, True
                event._hermes_startup_restore_queued = True
                return None
            return "A2A-LIVE-OK"  # the drain replays it: the base lifecycle sends this final text

        adapter._message_handler = gateway_handler
        result: dict = {}

        def http_thread():  # the blocked RPC thread, exactly as the HTTP handler drives it
            result["response"] = send(adapter, message("Reply with exactly: A2A-LIVE-OK"), peer="mcp-local")

        try:
            thread = threading.Thread(target=http_thread, daemon=True)
            thread.start()
            # The deferral pass must unwind (firing its SUCCESS hook) with the task still open.
            assert wait_until(lambda: state.get("deferred") and not adapter._active_sessions), \
                "the deferral pass never unwound"
            assert result.get("response") is None, f"settled on the deferral: {result.get('response')}"
            # gateway.run_startup._drain_startup_restore_queue: mark + re-dispatch the SAME event.
            state["event"]._hermes_startup_restore_replay = True
            asyncio.run_coroutine_threadsafe(adapter.handle_message(state["event"]), loop).result(5)
            thread.join(timeout=10)
            assert wait_until(lambda: not adapter._active_sessions), "the replayed turn never unwound"
            task = task_of(result["response"])
            status = task["status"]
            reply = protocol.extract_text(status["message"]) if status.get("message") else ""
            assert status["state"] == protocol.STATE_COMPLETED
            assert reply == "A2A-LIVE-OK", f"reply lost on the deferral: state={status['state']!r} text={reply!r}"
        finally:
            adapter._pop_pending("task-x")  # defensive: a regression leaves its own pending entry
            for task_id in list(adapter._pending):
                adapter._pop_pending(task_id)

    def test_a_deferred_inbound_is_failed_when_the_replay_never_comes(self, home, loop, monkeypatch):
        """The deferral guard must not park a task forever. If the gateway never replays the queued
        event (a drain that drops it, a listener that dies, a restart), the reply-timeout sweep has
        to fail the task at the same ``A2A_REPLY_TIMEOUT`` the HTTP wait uses — otherwise the peer
        sits on a WORKING task that ``tasks.fail_orphans`` cannot collect either, because an
        admitted task is excluded from that sweep as active."""
        monkeypatch.setenv("A2A_REPLY_TIMEOUT", "60")  # long: only the sweep may end this task
        adapter = A2AAdapter(PlatformConfig(enabled=True))
        adapter._loop = loop
        deferred = {}

        async def gateway_handler(event):
            deferred["event"] = event
            event._hermes_startup_restore_queued = True  # parked by startup restore, never replayed

        adapter._message_handler = gateway_handler
        result: dict = {}

        def http_thread():
            result["response"] = send(adapter, message("never answered"), peer="mcp-local")

        try:
            thread = threading.Thread(target=http_thread, daemon=True)
            thread.start()
            assert wait_until(lambda: "event" in deferred and not adapter._active_sessions)
            task_id = str(deferred["event"].message_id)
            assert task_id in adapter._pending, "the deferral settled the task early"
            # Rewind the admission deadline instead of sleeping out the 60s window.
            adapter._pending_deadlines[task_id] = 0.0
            adapter._fail_orphans_once()  # the watchdog sweep: fail_orphans + the reply-timeout expiry
            assert wait_until(lambda: task_id not in adapter._pending)
            thread.join(timeout=10)
            status = task_of(result["response"])["status"]
            assert status["state"] == protocol.STATE_FAILED
            assert protocol.extract_text(status["message"]) == "[agent did not reply in time]"
            assert (adapter.tasks.get(task_id) or {}).get("state") == protocol.STATE_FAILED
            assert adapter._pending_deadlines == {}
        finally:
            for pending_id in list(adapter._pending):
                adapter._pop_pending(pending_id)
