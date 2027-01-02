"""``run_agent`` outside a chat, against a real HTTP model endpoint, and the run's own process."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.swarm import host, runtime


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A loopback model. ``reply(messages)`` returns the assistant message."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, kind, body):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send("application/json", b'{"data": [{"id": "fake", "context_length": 200000}]}')

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.tools = {tool["function"]["name"] for tool in request.get("tools") or []}
            message = server.reply(request["messages"])
            finish = "tool_calls" if message.get("tool_calls") else "stop"
            base = {"id": "x", "created": 1, "model": "fake", "usage": {
                "prompt_tokens": 9, "completion_tokens": 9, "total_tokens": 18}}
            if request.get("stream"):
                chunk = {**base, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": message, "finish_reason": finish}]}
                self._send("text/event-stream", f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
            else:
                self._send("application/json", json.dumps({**base, "object": "chat.completion", "choices": [
                    {"index": 0, "message": message, "finish_reason": finish}]}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "model": {"provider": "custom", "base_url": f"http://127.0.0.1:{server.server_port}/v1", "default": "fake",
                  "context_length": 200000},
        "platform_toolsets": {"cli": ["terminal", "file"], "telegram": ["terminal"]}}), encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.setattr(runtime, "_hosts", {})
    monkeypatch.setattr(runtime, "_slots", None)
    monkeypatch.setattr(runtime, "_stopped", threading.Event())
    monkeypatch.setattr(host, "prepare_process", lambda: None)
    yield server
    runtime.close_hosts()
    server.shutdown()
    server.server_close()


def test_an_answer_longer_than_a_parent_could_hold_comes_back_whole(model, tmp_path):
    rows = [f"row {i} of the audit" for i in range(3000)]
    model.reply = lambda _messages: {"role": "assistant", "content": json.dumps({"rows": rows})}
    run = runtime.run_agent("audit", schema={"type": "object", "required": ["rows"]}, cwd=tmp_path)
    assert run.ok, run
    assert run.data == {"rows": rows}


def test_a_dangerous_command_is_denied_as_for_any_subagent(model, tmp_path, monkeypatch):
    for name, value in host.process_env({"HERMES_EXEC_ASK": "1", "HERMES_SESSION_KEY": "the-chat"}).items():
        monkeypatch.setenv(name, value)
    assert not {"HERMES_EXEC_ASK", "HERMES_SESSION_KEY"} & set(host.process_env(os.environ))
    target = tmp_path / "keep"
    target.mkdir()
    results = []

    def reply(messages):
        if messages[-1]["role"] == "tool":
            results.append(messages[-1]["content"])
            return {"role": "assistant", "content": "done"}
        arguments = json.dumps({"command": f"rm -rf {target}"})
        return {"role": "assistant", "content": None, "tool_calls": [
            {"index": 0, "id": "c1", "type": "function", "function": {"name": "terminal", "arguments": arguments}}]}

    model.reply = reply
    runtime.run_agent("clean up", cwd=tmp_path, toolsets=["terminal"])
    assert json.loads(results[0])["status"] == "blocked"
    assert target.is_dir()


def test_a_run_whose_process_died_reads_as_crashed_and_an_ended_one_does_not(tmp_path):
    from agent.swarm.runs import create, find
    run = create(tmp_path / "audit.py", [], str(tmp_path))
    lock = run.lock()
    run.set_state("running", pid=1)
    assert find(run.id).state()["state"] == "running"
    os.close(lock)  # what the OS does when the process dies
    assert find(run.id).state()["state"] == "crashed"
    run.set_state("done")
    assert find(run.id).state()["state"] == "done"


def test_a_subagent_cannot_start_a_swarm(tmp_path, monkeypatch, capsys):
    from hermes_cli.swarm_verbs import run as verb
    monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", "1")
    monkeypatch.setattr(verb, "launch", lambda *_a, **_k: pytest.fail("started"))
    script = tmp_path / "s.py"
    script.write_text("pass", encoding="utf-8")
    assert verb.run(type("Args", (), {"file": str(script), "args": [], "wait": False})) == 1


@pytest.mark.parametrize("shell, has_file_tools", [
    ({}, True), ({"HERMES_SESSION_PLATFORM": "local"}, True), ({"HERMES_SESSION_PLATFORM": "telegram"}, False)])
def test_the_agents_get_the_tools_of_the_surface_that_started_the_swarm(
        model, tmp_path, monkeypatch, shell, has_file_tools):
    for name, value in host.process_env(shell).items():
        monkeypatch.setenv(name, value)
    model.reply = lambda _messages: {"role": "assistant", "content": "done"}
    assert runtime.run_agent("look", cwd=tmp_path).ok
    assert "terminal" in model.tools
    assert ("read_file" in model.tools) is has_file_tools


def test_a_resume_from_a_terminal_keeps_the_tools_of_the_chat_that_started_the_run(tmp_path, monkeypatch):
    from agent.swarm.runs import create
    from hermes_cli import _subprocess_compat
    from hermes_cli.swarm_verbs import _shared
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    run = create(tmp_path / "audit.py", [], str(tmp_path))
    monkeypatch.delenv("HERMES_SESSION_PLATFORM")
    started = {}

    def popen(_argv, *, env, **_):
        started.update(env)
        run.set_state("done")

    monkeypatch.setattr(_subprocess_compat, "popen_detached", popen)
    assert _shared.launch(run)
    assert host.starting_platform(started) == "telegram"


def test_waiting_for_a_run_says_how_to_go_on_before_it_starts(tmp_path, monkeypatch, capsys):
    from hermes_cli.swarm_verbs import run as verb
    printed = []
    monkeypatch.setattr(verb, "launch", lambda run, **_: printed.append((run.id, capsys.readouterr().out)))
    script = tmp_path / "s.py"
    script.write_text("pass", encoding="utf-8")
    verb.run(type("Args", (), {"file": str(script), "args": [], "wait": True}))
    [(run_id, text)] = printed
    assert f"hermes swarm resume {run_id}" in text
