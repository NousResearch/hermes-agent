"""An opted-in ACP client delivers safe deltas before the prompt RPC returns."""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from agent.acp_client import ACPClient
from agent.turn_api_call import _should_stream
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("posix")

_BODY = json.dumps({"id": "call_1", "type": "function", "function": {"name": "hermes_probe", "arguments": '{"value":"SECRET </tool_call>"}'}})
_PEER = '''
import json, sys
from pathlib import Path

chunks = json.loads(sys.argv[1])
def send(**message):
    print(json.dumps(dict(jsonrpc="2.0", **message)), flush=True)
def emit(text, kind="agent_message_chunk", session_id="session"):
    send(method="session/update", params={"sessionId": session_id, "update": {
        "sessionUpdate": kind, "content": {"type": "text", "text": text}}})
for line in sys.stdin:
    msg = json.loads(line)
    method = msg["method"]
    if method == "session/prompt":
        emit("stray thought", "agent_thought_chunk", "other")
        emit("stray answer", session_id="other")
        emit("thinking", "agent_thought_chunk")
        emit("Opening ")
        # Wait until the test consumes the first live chunks before replying.
        sys.stdin.readline()
        for chunk in chunks:
            emit(chunk)
        result = {"stopReason": "end_turn"}
    elif method == "session/new":
        result = {"sessionId": "session"}
    else:
        result = {"protocolVersion": 1}
    send(id=msg["id"], result=result)
'''


class StreamingACP(ACPClient):
    supports_streaming = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.started = Event()
        self.released = Event()
        self.children = []

    def _spawn(self):
        proc = super()._spawn()
        self.children.append(proc)
        self.started.set()
        return proc

    def _release_process(self, proc):
        super()._release_process(proc)
        self.released.set()


def _client(tmp_path: Path, chunks: list[str]) -> StreamingACP:
    return StreamingACP(command=sys.executable, args=["-u", "-c", _PEER, json.dumps(chunks)], acp_cwd=str(tmp_path))


def _open(client):
    return client.chat.completions.create(stream=True, timeout=8, messages=[{"role": "user", "content": "Test"}])


def _continue(proc):
    proc.stdin.write("continue\n")
    proc.stdin.flush()


@pytest.mark.parametrize(("parts", "expected", "has_call"), [
    (["<to", "ol_call>", _BODY, "</tool", "_call>", " tail"], "Opening\ntail", True),
    (["<tool_", "call>", _BODY, "</tool_cal"], "Opening", False),
    (["<tool", "_cal"], "Opening", False),
    (["<tool_", "call>{garbled SECRET", "</tool_call>"], "Opening", False),
    (["next", " ", "words."], "Opening next words.", False),
])
def test_live_prefix_before_prompt_result_and_no_tool_payload_or_replay(tmp_path, parts, expected, has_call):
    client = _client(tmp_path, parts)
    with ThreadPoolExecutor() as pool:
        request = pool.submit(_open, client)
        assert client.started.wait(5)
        proc = client.children[0]
        try:
            # Base used to block in create() until the end; the peer is waiting on us.
            stream = request.result(timeout=3)
            iterator = iter(stream)
            first = [pool.submit(next, iterator).result(timeout=3) for _ in range(2)]
            assert first[0].choices[0].delta.reasoning_content == "thinking"
            assert first[1].choices[0].delta.content == "Opening"
            assert all(choice.finish_reason is None for chunk in first for choice in chunk.choices)
            assert not client.released.is_set()
            _continue(proc)
            chunks = first + pool.submit(list, iterator).result(timeout=5)
        finally:
            client.close()
    choices = [choice for c in chunks for choice in c.choices]
    assert "".join(c.delta.content or "" for c in choices) == expected
    assert "".join(c.delta.reasoning_content or "" for c in choices) == "thinking"
    assert [c.finish_reason for c in choices if c.finish_reason] == ["tool_calls" if has_call else "stop"]
    calls = [call for c in choices for call in c.delta.tool_calls or []]
    assert [x.function.name for x in calls] == (["hermes_probe"] if has_call else [])
    assert sum(c.usage is not None for c in chunks) == 1


def test_close_reaps_only_the_cancelled_stream_child(tmp_path):
    client = _client(tmp_path, ["end"])
    with ThreadPoolExecutor() as pool:
        first = pool.submit(_open, client).result(timeout=3)
        a = iter(first)
        second = None
        try:
            assert pool.submit(next, a).result(timeout=3).choices[0].delta.reasoning == "thinking"
            second = pool.submit(_open, client).result(timeout=3)
            b = iter(second)
            assert pool.submit(next, b).result(timeout=3).choices[0].delta.reasoning == "thinking"
            child_a, child_b = client.children
            first.close()
            assert client.released.wait(3)
            assert child_a.poll() is not None
            assert child_b.poll() is None
            assert list(a) == []
            _continue(child_b)
            assert [c.choices[0].finish_reason for c in list(b) if c.choices][-1] == "stop"
        finally:
            first.close()
            if second is not None:
                second.close()
            client.close()


@pytest.mark.parametrize("abort", [True, False], ids=["abort", "deadline"])
def test_held_acp_tree_drains_and_releases_its_pipe_readers(tmp_path, abort):
    # The helper inherits both output pipes; terminating only the leader leaves
    # the pumps blocked. The fallback file also closes it if an assertion fails.
    helper = '''
import time
from pathlib import Path
deadline = time.monotonic() + 15
while time.monotonic() < deadline and not Path('fixture-cleanup').exists():
    time.sleep(.02)
'''
    peer = _PEER.replace("    if method == \"session/prompt\":\n", f'''    if method == "session/prompt":
        import subprocess
        child = subprocess.Popen([sys.executable, "-c", {helper!r}])
        Path("helper-pid").write_text(str(child.pid))
''')

    client = StreamingACP(command=sys.executable, args=["-u", "-c", peer, "[]"], acp_cwd=str(tmp_path))
    stream = client.chat.completions.create(stream=True, timeout=8 if abort else 2,
                                           messages=[{"role": "user", "content": "Held peer"}])
    try:
        with ThreadPoolExecutor() as pool:
            iterator = iter(stream)
            assert pool.submit(lambda: next(iterator)).result(timeout=5).choices[0].delta.reasoning == "thinking"
            child = client.children[0]
            helper_pid = int((tmp_path / "helper-pid").read_text())
            assert os.getpgid(helper_pid) == child.pid != os.getpgrp()
            if abort:
                stream.close()
                assert list(iterator) == []
            else:
                with pytest.raises(TimeoutError, match="session/prompt"):
                    pool.submit(list, iterator).result(timeout=5)
        assert child.returncode is not None
        assert child.stdout.closed and child.stderr.closed
    finally:
        (tmp_path / "fixture-cleanup").touch()
        stream.close()
        client.close()


def test_close_during_spawn_reaps_a_child_that_registers_late(tmp_path, monkeypatch):
    client = _client(tmp_path, [])
    start, unblock = Event(), Event()
    spawn = client._spawn

    def delayed_spawn():
        proc = spawn()
        start.set()
        assert unblock.wait(5)
        return proc

    monkeypatch.setattr(client, "_spawn", delayed_spawn)
    stream = _open(client)
    try:
        assert start.wait(5)
        stream.abort()
        unblock.set()
        stream.close()
        assert client.released.wait(5)
        assert client.children[0].returncode is not None
        assert list(stream) == []
    finally:
        unblock.set()
        stream.close()
        client.close()


@pytest.mark.parametrize("cancel_before_registration", [False, True], ids=["registered", "late-create"])
def test_attempt_interrupt_reaps_only_its_child_and_leaves_two_siblings(tmp_path, cancel_before_registration):
    from agent.chat_completion_helpers import _StreamingCall

    def attempt():
        agent = SimpleNamespace(_interrupt_requested=False, _capture_rate_limits=lambda _: None,
                                _capture_credits=lambda _: None, _capture_nous_model_switch=lambda _: None,
                                _stream_diag_capture_response=lambda *_: None,
                                _check_openrouter_cache_status=lambda _: None)
        call = _StreamingCall(agent, {}, None)
        return call, call._start_stream_attempt()

    # The first prompt is silent and never returns a result. The other two
    # peers on the same client deliver deltas and complete normally.
    peer = _PEER.replace('        emit("thinking", "agent_thought_chunk")', '''        if not Path("silent-prompt-entered").exists():
            Path("silent-prompt-entered").touch()
            sys.stdin.readline()
            raise SystemExit(91)
        emit("thinking", "agent_thought_chunk")''')
    client = StreamingACP(command=sys.executable, args=["-u", "-c", peer, '["sibling result"]'], acp_cwd=str(tmp_path))
    calls = [attempt() for _ in range(3)]
    streams, readers = [], []
    try:
        with ThreadPoolExecutor() as pool:
            for index, (call, ident) in enumerate(calls):
                stream = _open(client)
                streams.append(stream)
                reader = iter(stream)
                readers.append(reader)
                if index == 0:
                    wait_until((tmp_path / "silent-prompt-entered").exists, timeout=3)
                else:
                    assert pool.submit(next, reader).result(timeout=3).choices[0].delta.reasoning == "thinking"
                if index != 0 or not cancel_before_registration:
                    call._chat_stream_created(stream, ident)
            canceled, ident = calls[0]
            target, *siblings = client.children
            assert all(p.returncode is None for p in client.children)
            canceled._cancel_current_stream_attempt("fixture interrupt")
            canceled.clients.close_once("fixture interrupt")
            if cancel_before_registration:
                canceled._chat_stream_created(streams[0], ident)
            # No global client teardown to make these assertions pass.
            assert pool.submit(list, readers[0]).result(timeout=3) == []
            streams[0]._worker.join(timeout=3)
            assert not streams[0]._worker.is_alive()
            assert target.returncode is not None and target.stdout.closed and target.stderr.closed
            with pytest.raises(ProcessLookupError):
                os.kill(target.pid, 0)
            assert all(p.poll() is None for p in siblings)
            for proc, reader in zip(siblings, readers[1:]):
                _continue(proc)
                choices = [choice for chunk in pool.submit(list, reader).result(timeout=3) for choice in chunk.choices]
                assert "".join(c.delta.content or "" for c in choices) == "Opening sibling result"
                assert [c.finish_reason for c in choices if c.finish_reason] == ["stop"]
    finally:
        for stream in streams:
            stream.close()
        client.close()


def test_shared_acp_streaming_requires_client_and_provider_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr("providers.get_provider_profile", lambda _: SimpleNamespace(supports_streaming=True))
    agent = SimpleNamespace(provider="vendor", base_url="acp://vendor", client=_client(tmp_path, []),
                            _has_stream_consumers=lambda: True)
    assert _should_stream(agent)
    agent.client.supports_streaming = False
    assert not _should_stream(agent)
    agent.client.supports_streaming = True
    monkeypatch.setattr("providers.get_provider_profile", lambda _: SimpleNamespace())
    assert not _should_stream(agent)
    monkeypatch.setattr("providers.get_provider_profile", lambda _: SimpleNamespace(supports_streaming=True))
    agent._disable_streaming = True
    assert not _should_stream(agent)


def test_staged_tool_turn_only_releases_activity_until_the_result(tmp_path):
    client = _client(tmp_path, ["<tool_call>", _BODY, "</tool_call>"])
    tools = [{"type": "function", "function": {"name": "hermes_probe", "parameters": {"type": "object"}}}]
    stream = client.chat.completions.create(stream=True, timeout=8, tools=tools)
    try:
        with ThreadPoolExecutor() as pool:
            iterator = iter(stream)
            first = pool.submit(next, iterator).result(timeout=3)
            assert first.hermes_acp_activity is True and first.choices == [] and first.usage is None
            assert first.hermes_acp_activity_live is False
            assert not client.released.is_set()
            _continue(client.children[0])
            chunks = pool.submit(list, iterator).result(timeout=5)
        assert not any(getattr(chunk, "hermes_acp_activity", False) for chunk in chunks)
        choices = [choice for chunk in chunks for choice in chunk.choices]
        assert "".join(c.delta.content or "" for c in choices) == "Opening"
        assert "".join(c.delta.reasoning_content or "" for c in choices) == "thinking"
        assert [c.finish_reason for c in choices if c.finish_reason] == ["tool_calls"]
    finally:
        stream.close()


def test_peer_failure_terminates_stream_after_partial_output(tmp_path):
    peer = _PEER.replace('        sys.stdin.readline()', '        sys.exit("fixture peer crashed")')
    client = StreamingACP(command=sys.executable, args=["-u", "-c", peer, "[]"], acp_cwd=str(tmp_path))
    stream = _open(client)
    try:
        with ThreadPoolExecutor() as pool:
            iterator = iter(stream)
            assert pool.submit(next, iterator).result(timeout=3).choices[0].delta.reasoning == "thinking"
            assert pool.submit(next, iterator).result(timeout=3).choices[0].delta.content == "Opening"
            with pytest.raises(RuntimeError, match="fixture peer crashed"):
                pool.submit(next, iterator).result(timeout=3)
        assert client.released.is_set()
        assert client.children[0].stdout.closed and client.children[0].stderr.closed
    finally:
        stream.close()
