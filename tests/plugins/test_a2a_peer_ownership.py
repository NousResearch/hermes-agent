"""Per-peer ownership of A2A tasks and contexts (spec 3.3.2 / 13.1): with named peer tokens, a
peer never reads, lists, cancels or continues another peer's work."""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.request

import pytest

from hermes_constants import get_hermes_home
from plugins.platforms.a2a import protocol
from tests.plugins.test_a2a_plugin import _make_live_adapter, _post_json, _send_body
from tests.waiting import wait_until

_ALICE, _BOB = ({"Authorization": f"Bearer {t}"} for t in ("tok-alice", "tok-bob"))


def _named_peers(monkeypatch) -> None:
    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("A2A_PEER_TOKENS", "alice:tok-alice,bob:tok-bob")


def _rpc(base, headers, method, params):
    return _post_json(base + "/", {"jsonrpc": "2.0", "id": "1", "method": method, "params": params}, headers)


def _logs_unwritable(monkeypatch) -> None:
    """Conversation logs can be read but not created: the log directory refuses new entries."""
    def refuse(path):
        raise PermissionError(f"read-only: {path}")

    monkeypatch.setattr(protocol, "mkdir_under_hermes_home", refuse)


def _serve(adapter, scenario):
    """Run ``scenario()`` (blocking HTTP calls) against the connected adapter; return its result."""
    async def run():
        assert await adapter.connect() is True
        try:
            return await asyncio.to_thread(scenario)
        finally:
            await adapter.disconnect()

    return asyncio.run(run())


def _subscribe(base, headers, task_id):
    body = {"jsonrpc": "2.0", "id": "1", "method": "SubscribeToTask", "params": {"id": task_id}}
    req = urllib.request.Request(base + "/", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    return urllib.request.urlopen(req, timeout=10)


def test_unfinished_quota_counts_interrupted_tasks_and_releases_on_cancel(monkeypatch):
    _named_peers(monkeypatch)
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: "[INPUT_REQUIRED] more?")
    monkeypatch.setattr(adapter.tasks, "_MAX_OWNER_UNFINISHED", 1, raising=False)

    def send(headers, ctx):
        return _rpc(base, headers, "SendMessage", _send_body("hi", ctx=ctx)["params"])

    def scenario():
        bob = send(_BOB, "bob-wait")["result"]["task"]
        assert bob["status"]["state"] == protocol.STATE_INPUT_REQUIRED
        assert send(_BOB, "not-claimed")["error"]["code"] == protocol.ERR_RATE_LIMITED
        assert protocol.context_owner("not-claimed") is None
        assert _rpc(base, _BOB, "ListTasks", {})["result"]["totalSize"] == 1
        alice = send(_ALICE, "not-claimed")["result"]["task"]
        assert _rpc(base, _BOB, "GetTask", {"id": alice["id"]})["error"]["code"] == protocol.ERR_TASK_NOT_FOUND
        assert _rpc(base, _BOB, "CancelTask", {"id": bob["id"]})["result"]["status"]["state"] == protocol.STATE_CANCELED
        assert "result" in send(_BOB, "bob-next")

    _serve(adapter, scenario)


def test_subscribe_quotas_hold_until_stream_closes(monkeypatch):
    _named_peers(monkeypatch)
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: None)

    async def hold(event):
        pass  # Leave the public task unfinished until the test cancels it.

    monkeypatch.setattr(adapter, "_dispatch_local", hold)
    monkeypatch.setattr(adapter.tasks, "_MAX_OWNER_SUBSCRIPTIONS", 1, raising=False)
    monkeypatch.setattr(adapter.tasks, "_MAX_SUBSCRIPTIONS", 2, raising=False)

    def send(headers):
        params = _send_body("hi", extra_params={"configuration": {"returnImmediately": True}})["params"]
        task = _rpc(base, headers, "SendMessage", params)["result"]["task"]
        assert task["status"]["state"] == protocol.STATE_WORKING, task
        return task["id"]

    def refused(headers, tid, code):
        with _subscribe(base, headers, tid) as response:
            assert response.headers.get_content_type() == "application/json"
            assert json.load(response)["error"]["code"] == code

    def scenario():
        bob, other_bob = send(_BOB), send(_BOB)
        with _subscribe(base, _BOB, bob) as stream:
            assert stream.headers.get_content_type() == "text/event-stream"
            refused(_BOB, other_bob, protocol.ERR_RATE_LIMITED)
            alice = send(_ALICE)
            monkeypatch.setattr(adapter.tasks, "_MAX_SUBSCRIPTIONS", 1)
            refused(_ALICE, alice, protocol.ERR_RATE_LIMITED)
            refused(_ALICE, bob, protocol.ERR_TASK_NOT_FOUND)
            monkeypatch.setattr(adapter.tasks, "_MAX_SUBSCRIPTIONS", 2)
            with _subscribe(base, _ALICE, alice) as alice_stream:
                assert alice_stream.headers.get_content_type() == "text/event-stream"

                canceled = _rpc(base, _BOB, "CancelTask", {"id": bob})["result"]
                assert canceled["status"]["state"] == protocol.STATE_CANCELED
                assert protocol.STATE_CANCELED.encode() in stream.read()
                with _subscribe(base, _BOB, other_bob) as reopened:
                    assert reopened.headers.get_content_type() == "text/event-stream"
                    _rpc(base, _BOB, "CancelTask", {"id": other_bob})
                    assert protocol.STATE_CANCELED.encode() in reopened.read()
                _rpc(base, _ALICE, "CancelTask", {"id": alice})
                assert protocol.STATE_CANCELED.encode() in alice_stream.read()

    _serve(adapter, scenario)


def test_terminal_quota_prefers_evicting_from_the_most_represented_owner(monkeypatch):
    _named_peers(monkeypatch)
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: "ok")
    monkeypatch.setattr(adapter.tasks, "_MAX_OWNER_TERMINAL", 3, raising=False)
    monkeypatch.setattr(adapter.tasks, "_MAX_TERMINAL", 3)

    def scenario():
        def send(headers):
            return _rpc(base, headers, "SendMessage", _send_body("hi")["params"])["result"]["task"]["id"]

        alice = send(_ALICE)
        bob = [send(_BOB) for _ in range(4)]
        assert _rpc(base, _ALICE, "GetTask", {"id": alice})["result"]["status"]["state"] == protocol.STATE_COMPLETED
        assert {t["id"] for t in _rpc(base, _BOB, "ListTasks", {})["result"]["tasks"]} == set(bob[-2:])
        monkeypatch.setattr(adapter.tasks, "_MAX_TERMINAL", 10)
        more = [send(_BOB) for _ in range(2)]
        assert {t["id"] for t in _rpc(base, _BOB, "ListTasks", {})["result"]["tasks"]} == {bob[-1], *more}

    _serve(adapter, scenario)


def test_named_peers_cannot_reach_each_others_tasks_or_contexts(monkeypatch):
    """With per-peer tokens, a task and its context belong to the peer that created them: another
    peer gets TaskNotFound on every task method, an empty ListTasks, and a rejected send into the
    context (never a dispatch into the owner's session). The owner keeps full access."""
    _named_peers(monkeypatch)
    dispatched: list = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: dispatched.append(event.source.user_id) or "ok")
    alice, bob = _ALICE, _BOB

    def rpc(headers, method, params):
        return _rpc(base, headers, method, params)

    def scenario():
        task = rpc(alice, "SendMessage", _send_body("remember teal-42")["params"])["result"]["task"]
        tid, ctx = task["id"], task["contextId"]
        refused = {m: rpc(bob, m, {"id": tid}).get("error", {}).get("code") for m in ("GetTask", "CancelTask")}
        bob_list = rpc(bob, "ListTasks", {})["result"]
        bob_send = rpc(bob, "SendMessage", _send_body("what did alice say?", ctx=ctx)["params"])["result"]["task"]
        alice_list = rpc(alice, "ListTasks", {})["result"]
        alice_again = rpc(alice, "SendMessage", _send_body("and again", ctx=ctx)["params"])["result"]["task"]
        return tid, refused, bob_list, bob_send, alice_list, alice_again, rpc(alice, "GetTask", {"id": tid})

    tid, refused, bob_list, bob_send, alice_list, alice_again, alice_get = _serve(adapter, scenario)
    assert refused == {"GetTask": protocol.ERR_TASK_NOT_FOUND, "CancelTask": protocol.ERR_TASK_NOT_FOUND}
    assert bob_list["tasks"] == [] and bob_list["totalSize"] == 0
    assert bob_send["status"]["state"] == protocol.STATE_REJECTED
    assert dispatched == ["alice", "alice"]  # bob's send never reached the agent
    assert tid in {t["id"] for t in alice_list["tasks"]} and bob_send["id"] not in {t["id"] for t in alice_list["tasks"]}
    assert alice_again["status"]["state"] == protocol.STATE_COMPLETED
    assert alice_get["result"]["status"]["state"] == protocol.STATE_COMPLETED


def test_push_configs_and_subscriptions_follow_task_ownership(monkeypatch):
    """Another peer cannot set, read, list or delete a task's push config, nor subscribe to it."""
    _named_peers(monkeypatch)
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: "ok")
    hook = {"url": "https://receiver.example/hook"}

    def scenario():
        tid = _rpc(base, _ALICE, "SendMessage", _send_body("hi")["params"])["result"]["task"]["id"]
        alice_set = _rpc(base, _ALICE, "CreateTaskPushNotificationConfig", {"taskId": tid, "pushNotificationConfig": hook})
        bob = {m: _rpc(base, _BOB, m, p).get("error", {}).get("code") for m, p in (
            ("CreateTaskPushNotificationConfig", {"taskId": tid, "pushNotificationConfig": {"url": "https://other.example/x"}}),
            ("GetTaskPushNotificationConfig", {"taskId": tid}),
            ("DeleteTaskPushNotificationConfig", {"taskId": tid}),
            ("SubscribeToTask", {"id": tid}))}
        bob_list = _rpc(base, _BOB, "ListTaskPushNotificationConfigs", {"taskId": tid})["result"]
        return alice_set, bob, bob_list, _rpc(base, _ALICE, "GetTaskPushNotificationConfig", {"taskId": tid})

    alice_set, bob, bob_list, alice_get = _serve(adapter, scenario)
    assert "result" in alice_set
    assert bob == dict.fromkeys(bob, protocol.ERR_TASK_NOT_FOUND)
    assert bob_list["configs"] == []  # same answer as for a task id that does not exist
    assert alice_get["result"]["pushNotificationConfig"] == hook  # bob's set and delete changed nothing


def test_push_config_sent_with_the_message_belongs_to_the_sender(monkeypatch):
    """A push config carried in the message itself is stored for the sender's task: while the task
    is in flight the sender reads it back and another peer gets task-not-found."""
    _named_peers(monkeypatch)
    # Both waits below poll over HTTP; keep the per-peer limit out of the way of a slow runner.
    monkeypatch.setenv("A2A_RATE_LIMIT", "100000")
    release = threading.Event()
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: release.wait(timeout=10) and "ok")
    hook = {"url": "https://receiver.example/inline"}
    params = {**_send_body("hi")["params"], "configuration": {"taskPushNotificationConfig": hook}}

    def scenario():
        sent: dict = {}
        sender = threading.Thread(target=lambda: sent.update(_rpc(base, _ALICE, "SendMessage", params)))
        sender.start()
        try:
            tasks = wait_until(lambda: _rpc(base, _ALICE, "ListTasks", {})["result"]["tasks"], timeout=10)
            tid = tasks[0]["id"]
            # The task is listed before its inline config is stored: wait for the config itself.
            alice = wait_until(lambda: (r := _rpc(base, _ALICE, "GetTaskPushNotificationConfig",
                                                  {"taskId": tid})).get("result") and r, timeout=10)
            return alice, _rpc(base, _BOB, "GetTaskPushNotificationConfig", {"taskId": tid})
        finally:
            release.set()
            sender.join(30)

    alice_get, bob_get = _serve(adapter, scenario)
    assert alice_get["result"]["pushNotificationConfig"]["url"] == hook["url"]
    assert bob_get["error"]["code"] == protocol.ERR_TASK_NOT_FOUND


def test_two_peers_naming_one_new_context_at_once_get_one_owner(monkeypatch):
    """Both peers name the same unused contextId at the same moment: exactly one is admitted and
    the other is rejected, even though neither has written to the conversation log yet."""
    _named_peers(monkeypatch)
    dispatched: list = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: dispatched.append(event.source.user_id) or "ok")
    # Each sender reads the log, then waits until the other is also checking: either queued on the
    # ownership lock or done reading the log beside it. No step waits on a timeout to proceed.
    both_checking, entries, readers = threading.Event(), [], []
    real_lock, real_owner = adapter._context_owners_lock, protocol.context_owner

    class CountingLock:
        def __enter__(self):
            entries.append(1)
            if len(entries) == 2:
                both_checking.set()
            return real_lock.__enter__()

        def __exit__(self, *exc):
            return real_lock.__exit__(*exc)

    def owner_once_both_checking(context_id):
        owner = real_owner(context_id)
        readers.append(1)
        if len(readers) == 2:
            both_checking.set()
        assert both_checking.wait(timeout=10)
        return owner

    adapter._context_owners_lock = CountingLock()
    monkeypatch.setattr(protocol, "context_owner", owner_once_both_checking)

    def scenario():
        states: dict = {}

        def send(name, headers):
            states[name] = _rpc(base, headers, "SendMessage", _send_body("hello", ctx="shared-ctx")["params"])["result"]["task"]["status"]["state"]

        threads = [threading.Thread(target=send, args=peer) for peer in (("alice", _ALICE), ("bob", _BOB))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        return states

    states = _serve(adapter, scenario)
    assert sorted(states.values()) == sorted([protocol.STATE_COMPLETED, protocol.STATE_REJECTED])
    assert dispatched == [next(name for name, state in states.items() if state == protocol.STATE_COMPLETED)]


def test_context_ids_that_would_share_a_log_file_are_refused(monkeypatch):
    """``project.v1`` would be logged in ``projectv1``'s file, so it is refused before it reaches
    the agent or the disk; ids already in file-name form (``ctx-…``, UUIDs) are served."""
    import uuid

    _named_peers(monkeypatch)
    dispatched: list = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: dispatched.append(event.text) or "ok")
    plain = ["projectv1", str(uuid.uuid4()), str(uuid.uuid4()).upper(), "ctx-0a1b_2c"]

    def scenario():
        return [_rpc(base, headers, "SendMessage", _send_body(ctx, ctx=ctx)["params"])["result"]["task"]["status"]["state"]
                for headers, ctx in ((_BOB, "project.v1"), (_BOB, "ctx/../projectv1"), (_BOB, "projectv\u00b9"),
                                     *((_ALICE, c) for c in plain))]

    states = _serve(adapter, scenario)
    assert states == [protocol.STATE_REJECTED] * 3 + [protocol.STATE_COMPLETED] * len(plain)
    assert [t for t in dispatched if "project.v1" in t or "../" in t or "\u00b9" in t] == []
    assert [m["role"] for m in protocol.load_conversation("projectv1")] == ["user", "agent"]  # stamps are not messages


def test_send_is_refused_when_its_owner_cannot_be_recorded(monkeypatch):
    """Ownership lives in the conversation log: when the first message's owner cannot be written
    there, the send is refused instead of reaching the agent as an unowned conversation."""
    _named_peers(monkeypatch)
    dispatched: list = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: dispatched.append(event.source.user_id) or "ok")
    _logs_unwritable(monkeypatch)

    def scenario():
        return _rpc(base, _ALICE, "SendMessage", _send_body("hi", ctx="unwritable")["params"])["result"]["task"]["status"]["state"]

    assert _serve(adapter, scenario) == protocol.STATE_REJECTED
    assert dispatched == []


def test_without_named_peers_nothing_is_claimed(monkeypatch):
    """Shared-token and localhost callers are one owner: no claim is recorded, so a log that
    cannot be written does not turn their sends away."""
    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("A2A_PEER_TOKENS", raising=False)
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: "ok")
    _logs_unwritable(monkeypatch)

    def scenario():
        return _rpc(base, {}, "SendMessage", _send_body("hi", ctx="unwritable")["params"])["result"]["task"]["status"]["state"]

    assert _serve(adapter, scenario) == protocol.STATE_COMPLETED


def test_without_named_peers_a_recorded_owner_still_holds(monkeypatch):
    """A context a named peer owns (recorded while peer tokens were configured) stays refused to a
    listener that now runs without them; unowned contexts and the shared pool's own stay open."""
    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("A2A_PEER_TOKENS", raising=False)
    dispatched: list = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: dispatched.append(event.text) or "ok")
    protocol.stamp_owner("alice-ctx", "alice")
    protocol.stamp_owner("pool-ctx", "")

    def scenario():
        return [_rpc(base, {}, "SendMessage", _send_body(ctx, ctx=ctx)["params"])["result"]["task"]["status"]["state"]
                for ctx in ("alice-ctx", "pool-ctx", "plain-ctx")]

    assert _serve(adapter, scenario) == [protocol.STATE_REJECTED, protocol.STATE_COMPLETED, protocol.STATE_COMPLETED]
    assert not [t for t in dispatched if "alice-ctx" in t]
    assert protocol.context_owner("plain-ctx") is None  # nothing is claimed without named peers


def test_a_claim_outlives_the_in_memory_cache(monkeypatch):
    """The owner cache is bounded. A context pushed out of it while its first message is still
    being admitted must still belong to that sender, not to the next client that names it."""
    _named_peers(monkeypatch)
    dispatched: list = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: dispatched.append(event.source.user_id) or "ok")
    adapter._MAX_CONTEXT_OWNERS = 1
    held, release = threading.Event(), threading.Event()
    real_max_turns = protocol.max_pingpong_turns

    def hold_first_admission():
        if not held.is_set():
            held.set()
            release.wait(timeout=10)
        return real_max_turns()

    monkeypatch.setattr(protocol, "max_pingpong_turns", hold_first_admission)

    def scenario():
        first: dict = {}
        sender = threading.Thread(target=lambda: first.update(
            _rpc(base, _ALICE, "SendMessage", _send_body("first", ctx="held-ctx")["params"])["result"]["task"]))
        sender.start()
        assert held.wait(timeout=10)
        other = _rpc(base, _ALICE, "SendMessage", _send_body("other", ctx="other-ctx")["params"])["result"]["task"]
        bob = _rpc(base, _BOB, "SendMessage", _send_body("me too", ctx="held-ctx")["params"])["result"]["task"]
        release.set()
        sender.join(30)
        return first["status"]["state"], other["status"]["state"], bob["status"]["state"]

    assert _serve(adapter, scenario) == (protocol.STATE_COMPLETED, protocol.STATE_COMPLETED, protocol.STATE_REJECTED)
    assert dispatched == ["alice", "alice"]


def test_an_empty_message_reserves_no_context(monkeypatch):
    """A send rejected as empty admits no turn, so it claims nothing: the context stays free."""
    _named_peers(monkeypatch)
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: "ok")

    def scenario():
        return [_rpc(base, headers, "SendMessage", _send_body(text, ctx="fresh-ctx")["params"])["result"]["task"]["status"]["state"]
                for headers, text in ((_BOB, ""), (_ALICE, "hello"))]

    assert _serve(adapter, scenario) == [protocol.STATE_REJECTED, protocol.STATE_COMPLETED]


def test_owner_is_read_from_the_head_of_the_log(monkeypatch):
    """The owner line opens a new context's log; damage further down (an undecodable tail) does
    not hide it, so the owner keeps the context and others stay refused."""
    _named_peers(monkeypatch)
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: "ok")
    logs = get_hermes_home() / "a2a_conversations"
    logs.mkdir(parents=True, exist_ok=True)
    filler = "".join(json.dumps({"ts": 0, "role": "user", "text": "x" * 100, "task_id": "t"}) + "\n" for _ in range(1000))
    (logs / "long-ctx.jsonl").write_bytes(
        (json.dumps({"ts": 0, "owner": "alice", "context_id": "long-ctx"}) + "\n" + filler).encode() + b"\xff\xfe\n")

    def scenario():
        return [_rpc(base, headers, "SendMessage", _send_body("hi", ctx="long-ctx")["params"])["result"]["task"]["status"]["state"]
                for headers in (_BOB, _ALICE)]

    assert _serve(adapter, scenario) == [protocol.STATE_REJECTED, protocol.STATE_COMPLETED]


def test_owner_survives_an_undecodable_line_in_a_short_log(monkeypatch):
    """Only the owner line has to be readable: bytes that do not decode on a later line of a short
    log neither lock the owner out nor open the context to others."""
    _named_peers(monkeypatch)
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: "ok")
    logs = get_hermes_home() / "a2a_conversations"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "short-ctx.jsonl").write_bytes(
        (json.dumps({"ts": 0, "owner": "alice", "context_id": "short-ctx"}) + "\n").encode() + b"\xff\n")

    def scenario():
        return [_rpc(base, headers, "SendMessage", _send_body("hi", ctx="short-ctx")["params"])["result"]["task"]["status"]["state"]
                for headers in (_BOB, _ALICE)]

    assert _serve(adapter, scenario) == [protocol.STATE_REJECTED, protocol.STATE_COMPLETED]


_ALICE_LINE = protocol._owner_line("alice", "bad-ctx").encode()
_UNREADABLE_OWNER_LOGS = {
    "undecodable owner value": _ALICE_LINE.replace(b"alice", b"al\xffice"),
    "only undecodable bytes": b"\xff\n",
    "undecodable bytes before an owner line": b"\xff\n" + _ALICE_LINE,
    "truncated owner record": _ALICE_LINE[:-8],
    "owner that is not a string": _ALICE_LINE.replace(b'"alice"', b"5"),
    "owner that is null": _ALICE_LINE.replace(b'"alice"', b"null"),
    "owner that is an object": _ALICE_LINE.replace(b'"alice"', b'{"name": "alice"}'),
}


@pytest.mark.parametrize("log", _UNREADABLE_OWNER_LOGS.values(), ids=_UNREADABLE_OWNER_LOGS.keys())
def test_a_log_whose_owner_cannot_be_read_is_refused(monkeypatch, log):
    """When the log cannot show who owns the context (bytes that do not decode before any owner
    line, an owner line that does not decode, an owner line cut off mid-record, or an owner that
    is not a string) the owner is unknown: every send is refused."""
    _named_peers(monkeypatch)
    dispatched: list = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: dispatched.append(event.source.user_id) or "ok")
    logs = get_hermes_home() / "a2a_conversations"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "bad-ctx.jsonl").write_bytes(log)

    def scenario():
        return [_rpc(base, headers, "SendMessage", _send_body("hi", ctx="bad-ctx")["params"])["result"]["task"]["status"]["state"]
                for headers in (_BOB, _ALICE)]

    assert _serve(adapter, scenario) == [protocol.STATE_REJECTED, protocol.STATE_REJECTED]
    assert dispatched == []


def _raw_line(line: bytes):
    return lambda: (get_hermes_home() / "a2a_conversations" / "msg-ctx.jsonl").write_bytes(line)


_MESSAGE_ONLY_LOGS = {
    "message text owner": lambda: protocol.persist_message("msg-ctx", "user", "owner"),
    'message text "owner"': lambda: protocol.persist_message("msg-ctx", "user", '"owner"'),
    "owner record inside message text": lambda: protocol.persist_message(
        "msg-ctx", "user", json.dumps({"owner": "bob", "context_id": "msg-ctx"})),
    "nested owner field": _raw_line(b'{"ts": 0, "role": "user", "text": "hi", "meta": {"owner": "bob"}}\n'),
    "JSON line that is not an object": _raw_line(b'["owner", "bob"]\n'),
    "cut-off message line": _raw_line(b'{"ts": 0, "role": "user", "text": "the owner'),
}


@pytest.mark.parametrize("write_log", _MESSAGE_ONLY_LOGS.values(), ids=_MESSAGE_ONLY_LOGS.keys())
def test_message_lines_that_mention_an_owner_leave_the_context_unowned(monkeypatch, write_log):
    """Only an owner record decides ownership: a message whose text, content or nested fields say
    "owner" is an ordinary message, so the unowned context stays usable and the first named
    client to send to it claims it."""
    _named_peers(monkeypatch)
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: "ok")
    (get_hermes_home() / "a2a_conversations").mkdir(parents=True, exist_ok=True)
    write_log()

    def scenario():
        return [_rpc(base, headers, "SendMessage", _send_body("hi", ctx="msg-ctx")["params"])["result"]["task"]["status"]["state"]
                for headers in (_ALICE, _BOB)]

    assert _serve(adapter, scenario) == [protocol.STATE_COMPLETED, protocol.STATE_REJECTED]
    assert protocol.context_owner("msg-ctx") == "alice"


def test_context_with_an_unreadable_log_is_refused(monkeypatch):
    """When the context's conversation log exists but cannot be read, its owner is unknown: the
    send is rejected rather than treated as a new, unowned conversation."""
    _named_peers(monkeypatch)
    dispatched: list = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: dispatched.append(event.source.user_id) or "ok")
    (get_hermes_home() / "a2a_conversations" / "held-ctx.jsonl").mkdir(parents=True)

    def scenario():
        return _rpc(base, _BOB, "SendMessage", _send_body("hi", ctx="held-ctx")["params"])["result"]["task"]["status"]["state"]

    assert _serve(adapter, scenario) == protocol.STATE_REJECTED
    assert dispatched == []


def test_secondary_listener_keeps_conversations_in_its_own_home(monkeypatch, tmp_path):
    """HTTP handler threads carry no profile scope: a secondary profile's listener must log (and
    so check ownership of) its conversations in its own home, not the launch profile's."""
    from agent.runtime_scope import bind_state, scope_for_profile

    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("A2A_PEER_TOKENS", raising=False)
    launch_logs = get_hermes_home() / "a2a_conversations"
    secondary = tmp_path / "profiles" / "sec"
    secondary.mkdir(parents=True)
    tokens = bind_state(scope_for_profile(secondary), hydrate_secrets=False)
    try:
        adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: "ok")
    finally:
        tokens.reset()

    def scenario():
        sent = _rpc(base, {}, "SendMessage", _send_body("hi", ctx="sec-ctx")["params"])["result"]["task"]["status"]["state"]
        stream = {**_send_body("hi", ctx="sec-stream-ctx"), "method": "SendStreamingMessage"}
        req = urllib.request.Request(base + "/", data=json.dumps(stream).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as r:
            streamed = r.read().decode("utf-8")
        return sent, streamed

    sent, streamed = _serve(adapter, scenario)
    assert sent == protocol.STATE_COMPLETED and protocol.STATE_COMPLETED in streamed
    for ctx in ("sec-ctx", "sec-stream-ctx"):
        assert (secondary / "a2a_conversations" / f"{ctx}.jsonl").is_file()
        assert not (launch_logs / f"{ctx}.jsonl").exists()


def test_owner_is_readable_after_a_log_that_ends_mid_line(monkeypatch):
    """A log whose last record lacks its newline (an interrupted write) must not swallow the owner
    line appended after it: the claim is readable once the first message is admitted."""
    _named_peers(monkeypatch)
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: "ok")
    logs = get_hermes_home() / "a2a_conversations"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "cut-ctx.jsonl").write_text(json.dumps({"ts": 0, "role": "user", "text": "earlier", "task_id": "t"}), encoding="utf-8")

    def scenario():
        return _rpc(base, _ALICE, "SendMessage", _send_body("hi", ctx="cut-ctx")["params"])["result"]["task"]["status"]["state"]

    assert _serve(adapter, scenario) == protocol.STATE_COMPLETED
    assert protocol.context_owner("cut-ctx") == "alice"
    assert [m["text"] for m in protocol.load_conversation("cut-ctx")] == ["earlier", "hi", "ok"]


def test_a_log_owned_under_another_spelling_is_refused(monkeypatch):
    """On a case-insensitive file system ``ABC`` opens ``abc``'s log. That log names ``abc`` as
    the context it belongs to, so a send to ``ABC`` is refused rather than claiming it."""
    _named_peers(monkeypatch)
    dispatched: list = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: dispatched.append(event.source.user_id) or "ok")
    logs = get_hermes_home() / "a2a_conversations"

    def scenario():
        first = _rpc(base, _ALICE, "SendMessage", _send_body("hi", ctx="abc")["params"])["result"]["task"]["status"]["state"]
        # What a case-insensitive file system shows for "ABC.jsonl": the "abc" log.
        (logs / "ABC.jsonl").write_bytes((logs / "abc.jsonl").read_bytes())
        return [first] + [_rpc(base, headers, "SendMessage", _send_body("hi", ctx="ABC")["params"])["result"]["task"]["status"]["state"]
                          for headers in (_BOB, _ALICE)]

    assert _serve(adapter, scenario) == [protocol.STATE_COMPLETED, protocol.STATE_REJECTED, protocol.STATE_REJECTED]
    assert dispatched == ["alice"]
