"""Classic terminal listener behavior over real viewer submit, receive, and startup paths."""

import asyncio
import hashlib
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from hermes_cli.gateway_agent import GatewayAgent
from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError
from hermes_cli.gateway_connection import NOT_SENT, CallStopped, GatewayConnection
from tests.hermes_cli.test_gateway_agent import FakeClient, SID, frame
from tests.waiting import wait_until

AUTHORITY_EPOCH = 3
GENERATION = 7
ADMISSION = "adm-1"
END = 2_000_000_000.25


def event(kind, payload, *, admission=ADMISSION, generation=GENERATION):
    wire = frame(kind, payload, admission=admission, generation=generation)
    wire["params"]["authority_epoch"] = AUTHORITY_EPOCH
    return wire


def completed(**kwargs):
    return event("message.complete", {"outcome": "completed", "status": "complete",
                                      "text": "synthetic reply"}, **kwargs)


class Owner(FakeClient):
    async def rpc(self, method, *, _timeout=None, **params):
        if method == "prompt.submit":
            await super().rpc(method, _timeout=_timeout, **params)
            return {"admission_id": ADMISSION, "status": "queued", "authority_epoch": AUTHORITY_EPOCH,
                    "execution_generation": None}
        if method == "prompt.receipt":
            return {"admission_id": ADMISSION, "status": "terminal", "outcome": "completed",
                    "execution_generation": GENERATION, "result": self.result}
        return await super().rpc(method, _timeout=_timeout, **params)


@pytest.fixture
def viewer():
    connections = []

    def build(script=(), result=None):
        owner = Owner(list(script), result=result)

        @asynccontextmanager
        async def connect():
            owner.events = asyncio.Queue()
            yield owner

        connection = GatewayConnection(connect=connect)
        connections.append(connection)
        connection.reattach(SID)
        return GatewayAgent(connection=connection, session_id=SID), owner

    yield build
    for connection in connections:
        connection.close()


@pytest.fixture
def listener(tmp_path, monkeypatch):
    installs = tmp_path / "profile"
    monkeypatch.setenv("HERMES_HOME", str(installs))

    def create(name="viewer-test", *, code=None, raise_on_accept=False):
        output = tmp_path / f"{name}.jsonl"
        entry = installs / "plugins" / name / "terminal_viewer.py"
        entry.parent.mkdir(parents=True)
        if code is None:
            code = (
                "import json\n"
                "def observe(event):\n"
                f"    with open({str(output)!r}, 'a', encoding='utf-8') as stream:\n"
                "        stream.write(json.dumps(event) + '\\n')\n"
                f"    if {raise_on_accept!r} and event['kind'] == 'accepted':\n"
                "        raise RuntimeError('listener failed')\n"
            )
        # A digest covers the original bytes, including CRLF line endings.
        entry.write_bytes(code.replace("\n", "\r\n").encode("utf-8"))
        plugins = {"enabled": [name], "terminal_viewer": {
            "plugin": name, "sha256": hashlib.sha256(entry.read_bytes()).hexdigest(),
        }}

        def read():
            if not output.exists():
                return []
            data = output.read_text(encoding="utf-8")
            return [json.loads(line) for line in data.splitlines(keepends=True) if line.endswith("\n")]

        return SimpleNamespace(plugins=plugins, read=read, entry=entry)

    return create


def bind(agent, sink):
    from hermes_cli.terminal_viewer_observer import load_terminal_viewer_observer
    observer = load_terminal_viewer_observer({"plugins": sink.plugins}, lambda current: current is agent)
    assert observer is not None
    agent.bind_viewer_observer(observer)


def push(agent, owner, *frames):
    for wire in frames:
        asyncio.run_coroutine_threadsafe(owner.events.put(wire), agent.connection.loop).result(5)


def run_turn(agent):
    outcome = []
    worker = threading.Thread(target=lambda: outcome.append(agent.run_conversation("synthetic prompt")), daemon=True)
    worker.start()
    worker.join(10)
    if worker.is_alive():
        agent._turn = None
        worker.join(5)
    assert outcome, "viewer turn did not finish"
    return outcome[0]


def flush(agent, sink):
    agent.report_viewer_usage(agent.session_id, {"reasoning_tokens": 8765})
    return wait_until(lambda: (rows := sink.read()) and rows[-1].get("reasoning_tokens") == 8765 and rows,
                      what="listener queue to drain")


@pytest.mark.parametrize("case", [
    "live", "failed", "interrupted", "partial", "refused", "not_sent", "stopped", "voice_stop", "disconnected",
    "no_admission", "wrong_generation", "advanced", "replay_gap", "same_socket_resume",
    "session_switch", "same_session_return", "adopted", "listener_raises",
])
def test_live_reply_requires_fresh_owned_lifecycle(viewer, listener, monkeypatch, case):
    started, done = event("message.start", {"text": "synthetic prompt"}), completed()
    endings = {
        "failed": [event("message.complete", {"outcome": "failed", "status": "error"})],
        "interrupted": [event("message.complete", {"outcome": "cancelled", "status": "interrupted"})],
        "disconnected": [],
        "no_admission": [completed(admission=None)],
        "wrong_generation": [completed(generation=GENERATION + 1)],
        "advanced": [event("message.start", {}, admission="follower", generation=GENERATION + 1), done],
        "replay_gap": [],
    }
    result = {
        "partial": {"final_response": "synthetic partial", "partial": True},
        "replay_gap": {"final_response": "synthetic recovered", "completed": True},
    }.get(case)
    script = [started, *endings.get(case, [done])]
    agent, owner = viewer(script, result=result)
    sink = listener(raise_on_accept=case == "listener_raises")
    bind(agent, sink)
    original = owner.rpc
    receipt_requested_at = []
    reached = threading.Event()
    release = threading.Event()
    failures = {"refused": GatewayRPCError("session_busy"), "not_sent": GatewayClientError(NOT_SENT),
                "stopped": CallStopped("prompt.submit")}
    if case == "adopted":
        agent.connection.state(SID).admitted_turn = {
            "text": "synthetic prompt", "admission_id": ADMISSION, "execution_generation": GENERATION,
        }
        # Deliver after the adopted turn has been armed, with no new submit.
        push(agent, owner, started, done)

    async def rpc(method, **params):
        if method == "prompt.submit":
            if case in failures:
                raise failures[case]
            if case == "voice_stop":
                return {"voice_stopped": True}
            if case == "same_socket_resume":
                reply = await Owner.rpc(owner, method, **params)
                reached.set()
                assert await asyncio.to_thread(release.wait, 5)
                return reply
        if method == "prompt.receipt":
            receipt_requested_at.append(time.time())
            if case in {"session_switch", "same_session_return"}:
                reached.set()
                assert await asyncio.to_thread(release.wait, 5)
        return await original(method, **params)

    monkeypatch.setattr(owner, "rpc", rpc)
    lost_events = {"disconnected": GatewayClientError("disposable connection lost"),
                   "replay_gap": event("session.replay_gap", {}, admission=None)}
    if case in set(lost_events) | {"session_switch", "same_session_return", "same_socket_resume"}:
        run_result = []
        runner = threading.Thread(target=lambda: run_result.append(run_turn(agent)), daemon=True)
        runner.start()
        try:
            if case in lost_events:
                wait_until(lambda: any(row["kind"] == "accepted" for row in sink.read()),
                           what="listener ownership before the transport loss")
                push(agent, owner, lost_events[case])
            else:
                assert reached.wait(5)
                if case == "same_socket_resume":
                    agent.connection.reattach(SID)
                else:
                    wait_until(lambda: any(row["kind"] == "accepted" for row in sink.read()),
                               what="listener ownership before session switch")
                    agent.session_id = "local-other"
                    if case == "same_session_return":
                        agent.session_id = SID
        finally:
            release.set()
            runner.join(10)
        assert run_result
    else:
        before = time.time()
        run_result = [run_turn(agent)]
    rows = flush(agent, sink)
    accepted = [row for row in rows if row["kind"] == "accepted"]
    replies = [row for row in rows if row["kind"] == "reply"]
    settled = [row for row in rows if row["kind"] == "settled"]
    if case not in {"live", "listener_raises"}:
        assert not replies
        if case in {"failed", "interrupted", "partial", "no_admission", "wrong_generation", "advanced",
                    "disconnected", "replay_gap", "session_switch", "same_session_return"}:
            accept, = accepted
            close, = settled
            expected = case if case in {"failed", "interrupted"} else "unobserved"
            assert close == {**{k: v for k, v in accept.items() if k != "accepted_at"},
                             "kind": "settled", "outcome": expected}
        if case in set(failures) | {"voice_stop", "same_socket_resume", "adopted"}:
            assert not accepted
        return
    assert not settled
    accept, = accepted
    reply, = replies
    common = {"version": 1, "viewer_id": accept["viewer_id"], "owner_pid": os.getpid(),
              "session_id": SID, "admission_id": ADMISSION, "execution_generation": GENERATION}
    assert accept == {**common, "kind": "accepted", "accepted_at": accept["accepted_at"]}
    assert reply == {**common, "kind": "reply", "outcome": "completed",
                     "reply_observed_at": reply["reply_observed_at"]}
    assert before <= reply["reply_observed_at"] <= receipt_requested_at[0]
    assert run_result[0]["final_response"] == "synthetic reply"


@pytest.mark.parametrize("replacement", ["refused", "not_sent", "stopped", "voice_stop"])
def test_turn_takeover_closes_accepted_admission_before_replacement_is_admitted(
    viewer, listener, monkeypatch, replacement,
):
    agent, owner = viewer([event("message.start", {}), completed()])
    sink = listener()
    bind(agent, sink)
    original = owner.rpc
    entered, release = threading.Event(), threading.Event()
    failure = {
        "refused": GatewayRPCError("session_busy"), "not_sent": GatewayClientError(NOT_SENT),
        "stopped": CallStopped("prompt.submit"),
    }.get(replacement)

    async def rpc(method, **params):
        if method == "prompt.submit" and params["text"] == "replacement":
            if failure is not None:
                raise failure
            return {"voice_stopped": True}
        if method == "prompt.receipt":
            entered.set()
            assert await asyncio.to_thread(release.wait, 5)
        return await original(method, **params)

    monkeypatch.setattr(owner, "rpc", rpc)
    results = []
    original_turn = threading.Thread(target=lambda: results.append(run_turn(agent)), daemon=True)
    original_turn.start()
    try:
        assert entered.wait(5)
        wait_until(lambda: any(row["kind"] == "accepted" for row in sink.read()),
                   what="listener ownership before replacement")
        agent.run_conversation("replacement")
        rows = flush(agent, sink)
        accepted, settled = [row for row in rows if row["kind"] != "usage"]
        assert accepted["kind"] == "accepted"
        assert settled == {**{k: v for k, v in accepted.items() if k != "accepted_at"},
                           "kind": "settled", "outcome": "unobserved"}
    finally:
        release.set()
        original_turn.join(10)
    assert results and results[0]["failed"]
    assert [row["kind"] for row in sink.read() if row["kind"] != "usage"] == ["accepted", "settled"]


def test_session_switch_closes_accepted_when_queued_reply_becomes_stale(viewer, listener, monkeypatch):
    agent, _ = viewer([event("message.start", {}), completed()])
    events = []
    entered, release = threading.Event(), threading.Event()

    def observe(row):
        events.append(row)
        if row["kind"] == "accepted":
            entered.set()
            assert release.wait(5)

    monkeypatch.setitem(sys.modules, "disposable_viewer_sink", SimpleNamespace(observe=observe))
    bind(agent, listener(code="from disposable_viewer_sink import observe\n"))
    try:
        assert run_turn(agent)["completed"]
        assert entered.wait(5)
        agent.session_id = "local-other"
        agent.report_viewer_usage(agent.session_id, {"input_tokens": 0})
    finally:
        release.set()
    wait_until(lambda: any(row["kind"] == "usage" for row in events), what="listener backlog to drain")
    accepted, settled = [row for row in events if row["kind"] != "usage"]
    assert accepted["kind"] == "accepted"
    assert settled == {**{k: v for k, v in accepted.items() if k != "accepted_at"},
                       "kind": "settled", "outcome": "unobserved"}


def test_shared_session_and_replayed_completion_keep_reply_with_sender(viewer, listener):
    started = event("message.start", {"text": "synthetic prompt"})
    done = completed()
    sender, sender_owner = viewer([started, done, done])
    peer, owner = viewer()
    sending_sink, peer_sink = listener("sender"), listener("peer")
    bind(sender, sending_sink)
    bind(peer, peer_sink)
    push(peer, owner, started, done, done)
    wait_until(lambda: peer.connection.events.qsize() == 3, what="foreign frames to reach peer")
    peer._drain_stale()
    run_turn(sender)
    epoch = sender.connection.epoch
    push(sender, sender_owner, GatewayClientError("disposable connection lost"))
    wait_until(lambda: sender.connection.closed, what="first socket to close")
    sender.connection.start(5)
    assert sender.connection.epoch == epoch + 1
    # A replayed duplicate on the new socket is drained. Even an owner acknowledging the
    # old admission again cannot emit another reply for this viewer.
    push(sender, sender_owner, done)
    run_turn(sender)
    assert [row["kind"] for row in flush(sender, sending_sink) if row["kind"] != "usage"] == [
        "accepted", "reply",
    ]
    assert [row["kind"] for row in flush(peer, peer_sink)] == ["usage"]


@pytest.mark.parametrize("fields, forwarded", [
    ({"input_tokens": 4}, {"input_tokens": 4}),
    ({"api_calls": 0, "input_tokens": 0}, {"api_calls": 0, "input_tokens": 0, "prompt_cache_warm_until": None}),
    ({"prompt_cache_warm_until": None, "output_tokens": False}, {"prompt_cache_warm_until": None}),
    ({"prompt_cache_warm_until": 0.0, "output_tokens": 0}, {"prompt_cache_warm_until": 0.0, "output_tokens": 0}),
    ({"cache_warm_until": END, "cache_read_tokens": 12}, {"prompt_cache_warm_until": END, "cache_read_tokens": 12}),
])
def test_idle_session_usage_keeps_native_scope_and_presence(viewer, listener, fields, forwarded):
    agent, owner = viewer()
    sink = listener()
    bind(agent, sink)
    push(agent, owner, event("session.usage", {
        **fields, "text": "do not forward", "provider": "do not forward", "runtime": {"opaque": True},
    }, admission=None))
    row, = wait_until(sink.read, what="idle metadata delivery")
    assert row == {"kind": "usage", "scope": "session", "version": 1, "owner_pid": os.getpid(),
                   "viewer_id": row["viewer_id"], "session_id": SID, **forwarded}


@pytest.mark.parametrize("source", ["snapshot", "live_on_return"])
def test_session_adoption_reports_live_usage_or_normalized_snapshot(viewer, listener, monkeypatch, source):
    from gateway.session_usage import tui_usage

    agent, owner = viewer()
    sink = listener()
    snapshot = {"input_tokens": 12, "output_tokens": 5, "api_calls": 1,
                "prompt_cache_warm_until": END}
    live = {"input_tokens": 0, "output_tokens": 9, "cache_read_tokens": 0, "api_calls": 2,
            "prompt_cache_warm_until": 0.0}
    original = owner.rpc

    async def rpc(method, **params):
        response = await original(method, **params)
        if method == "session.resume" and params["session_id"] == SID:
            response["info"] = {"usage": tui_usage(snapshot)}
        return response

    monkeypatch.setattr(owner, "rpc", rpc)
    agent.connection.reattach(SID)
    bind(agent, sink)
    if source == "live_on_return":
        push(agent, owner, event("session.usage", live, admission=None))
        wait_until(lambda: any(row.get("api_calls") == 2 for row in sink.read()),
                   what="live usage before switching away")
        agent.session_id = "local-other"
        agent.session_id = SID

    readings = [row for row in flush(agent, sink) if row.get("reasoning_tokens") != 8765]
    if source == "snapshot":
        reading, = readings
        assert {field: reading[field] for field in snapshot} == snapshot
        assert "cache_read_tokens" not in reading
    else:
        # The return itself must publish the current session's latest reading again.
        assert len(readings) >= 2
        assert {field: readings[-1].get(field) for field in live} == live
        assert readings[-1]["session_id"] == SID


def test_listener_keeps_startup_profile_context(viewer, listener, monkeypatch, tmp_path):
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    agent, _ = viewer()
    observed = []
    monkeypatch.setitem(
        sys.modules, "disposable_viewer_profile",
        SimpleNamespace(capture=lambda: observed.append(get_hermes_home())),
    )
    target = listener(code="from disposable_viewer_profile import capture\ncapture()\n"
                           "def observe(event):\n    capture()\n")
    session_home = target.entry.parents[2]
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "default-profile"))
    token = set_hermes_home_override(session_home)
    try:
        bind(agent, target)
    finally:
        reset_hermes_home_override(token)

    agent.report_viewer_usage(SID, {"input_tokens": 0})
    wait_until(lambda: len(observed) == 2, what="listener import and callback profile")
    assert observed == [session_home, session_home]


@pytest.mark.parametrize("case", ["enabled", "default_off", "disabled", "not_enabled", "modified",
                                  "safe_mode", "hosted", "symlink", "load_error"])
def test_normal_terminal_startup_loads_only_the_enabled_pinned_listener(viewer, listener, monkeypatch, case):
    import cli as cli_module
    from hermes_cli import plugins

    wire_agent, owner = viewer()
    target = listener(code="raise RuntimeError('listener import failed')\n" if case == "load_error" else None)

    def link_entry():
        original = target.entry.with_name("source.py")
        target.entry.rename(original)
        target.entry.symlink_to(original.name)

    setup = {
        "default_off": lambda: target.plugins.pop("terminal_viewer"),
        "disabled": lambda: target.plugins.update(disabled=target.plugins["enabled"]),
        "not_enabled": lambda: target.plugins.update(enabled=[]),
        "modified": lambda: target.entry.write_text("raise AssertionError('unpinned source ran')\n", encoding="utf-8"),
        "safe_mode": lambda: monkeypatch.setenv("HERMES_SAFE_MODE", "1"),
        "hosted": lambda: target.plugins.update(isolation="host"),
        "symlink": link_entry,
    }.get(case)
    if setup is not None:
        setup()

    monkeypatch.setitem(cli_module.CLI_CONFIG, "plugins", target.plugins)
    cli = cli_module.HermesCLI(compact=True)
    cli.session_id = SID
    cli._session_db = SimpleNamespace(connection=wire_agent.connection)
    monkeypatch.setattr(cli, "_claim_active_session", lambda *_: True)
    monkeypatch.setattr(cli, "_install_tool_callbacks", lambda: None)
    monkeypatch.setattr(cli, "_ensure_runtime_credentials", lambda: True)
    monkeypatch.setattr(cli, "_ensure_gateway_session", lambda: None)
    discovery = []
    monkeypatch.setattr(plugins, "discover_plugins", lambda *a, **k: discovery.append(True))

    class TerminalReady(Exception):
        pass

    def first_input():
        assert cli._init_agent()
        raise TerminalReady

    monkeypatch.setattr(cli, "_tui_print_startup", first_input)
    with pytest.raises(TerminalReady):
        cli.run()
    assert not discovery
    if case == "enabled":
        owner.script = [event("message.start", {}), completed()]
        assert run_turn(cli.agent)["final_response"] == "synthetic reply"
        assert [row["kind"] for row in flush(cli.agent, target) if row["kind"] != "usage"] == [
            "accepted", "reply",
        ]
    else:
        if case != "load_error":
            assert cli.agent.viewer_observer is None
        owner.script = [event("message.start", {}), completed()]
        assert run_turn(cli.agent)["final_response"] == "synthetic reply"
        assert not target.read()
