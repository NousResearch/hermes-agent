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


def _ask_to_delete(model, folder):
    """Makes the model ask for ``rm -rf`` once; the list receives what the terminal tool answered."""
    folder.mkdir(exist_ok=True)
    answers = []

    def reply(messages):
        if messages[-1]["role"] == "tool":
            answers.append(json.loads(messages[-1]["content"]))
            return {"role": "assistant", "content": "done"}
        arguments = json.dumps({"command": f"rm -rf {folder}"})
        return {"role": "assistant", "content": None, "tool_calls": [
            {"index": 0, "id": "c1", "type": "function", "function": {"name": "terminal", "arguments": arguments}}]}

    model.reply = reply
    return answers


def test_a_plain_python_program_gets_the_default_deny_too(model, tmp_path):
    from approval.context import _is_interactive_cli
    answers, before = _ask_to_delete(model, tmp_path / "keep"), {**os.environ}
    runtime.run_agent("clean up", cwd=tmp_path, toolsets=["terminal"])
    assert answers[0]["status"] == "blocked"
    assert (tmp_path / "keep").is_dir()
    assert not {**os.environ}.keys() - before.keys() - {"HERMES_SESSION_ID"} and not _is_interactive_cli()


def _launched(monkeypatch, run):
    """What ``launch`` starts for *run*: ``(arguments after the program, environment)``."""
    from hermes_cli import _subprocess_compat
    from hermes_cli.swarm_verbs import _shared
    started = []

    def popen(argv, *, env, **_):
        started.append((argv[argv.index("--profile"):] if "--profile" in argv else argv[argv.index("swarm"):], env))
        run.set_state("done")

    monkeypatch.setattr(_subprocess_compat, "popen_detached", popen)
    assert _shared.launch(run)
    return started[-1]


@pytest.mark.parametrize("place, allowed", [
    ({}, True), ({"HERMES_CRON_SESSION": "1"}, False), ({"HERMES_SINGLE_QUERY_SESSION": "1"}, False),
    ({"HERMES_SESSION_PLATFORM": "webhook"}, False), ({"HERMES_SESSION_PLATFORM": "api_server"}, False)],
    ids=["person", "cron", "single-query", "webhook", "api"])
@pytest.mark.parametrize("resumed_by_a_person", [False, True], ids=["start", "resume"])
def test_a_run_keeps_the_approval_limits_of_the_place_that_started_it(
        model, tmp_path, monkeypatch, place, allowed, resumed_by_a_person):
    from agent.swarm.runs import create
    from hermes_constants import get_hermes_home
    config = get_hermes_home() / "config.yaml"
    settings = json.loads(config.read_text(encoding="utf-8-sig"))
    settings.update(delegation={"subagent_auto_approve": True}, platform_toolsets={"webhook": ["terminal"]})
    config.write_text(json.dumps(settings), encoding="utf-8")
    for name, value in place.items():
        monkeypatch.setenv(name, value)
    run = create(tmp_path / "audit.py", [], str(tmp_path))
    if resumed_by_a_person:
        for name in place:
            monkeypatch.delenv(name)
    _, env = _launched(monkeypatch, run)
    for name in place:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    answers = _ask_to_delete(model, tmp_path / "keep")
    runtime.run_agent("clean up", cwd=tmp_path, toolsets=["terminal"])
    assert (answers[0].get("status") != "blocked") is allowed, answers
    assert (tmp_path / "keep").is_dir() is not allowed


def test_a_command_of_a_single_query_turn_in_the_gateway_says_so():
    from gateway.session_finite import finite_turn_scope
    from terminal_backends.local import _inject_session_context_env
    env = {"HERMES_SESSION_SINGLE_QUERY": "1"}  # an earlier turn's, on the same shell
    _inject_session_context_env(env)
    assert host.approval_limits(env) == {}
    with finite_turn_scope(True):
        _inject_session_context_env(env)
    assert host.approval_limits(env) == {"HERMES_SINGLE_QUERY_SESSION": "1"}


def test_a_run_of_the_default_profile_stays_there_while_another_one_is_active(tmp_path, monkeypatch, capsys):
    import sys
    from agent.swarm.runs import create
    from hermes_cli.main import _apply_profile_override
    from hermes_cli.swarm_verbs import _shared
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    (home / "profiles" / "work").mkdir(parents=True)
    (home / "active_profile").write_text("work", encoding="utf-8")
    run = create(tmp_path / "audit.py", [], str(tmp_path))
    argv, env = _launched(monkeypatch, run)
    monkeypatch.setenv("HERMES_HOME", env["HERMES_HOME"])
    monkeypatch.setattr(sys, "argv", ["hermes", *argv])
    _apply_profile_override()
    assert os.environ["HERMES_HOME"] == str(home)
    _shared.announce(run)
    assert f"hermes -p default swarm resume {run.id}" in capsys.readouterr().out


def test_a_stop_while_the_first_agent_is_prepared_reaches_it(model, tmp_path, monkeypatch):
    build, asked = host.build_host, []

    def stopped_meanwhile(cwd):
        runtime.stop_agents("stop")
        return build(cwd)

    monkeypatch.setattr(host, "build_host", stopped_meanwhile)
    model.reply = lambda messages: asked.append(messages) or {"role": "assistant", "content": "done"}
    assert runtime.run_agent("look", cwd=tmp_path).status == "interrupted"
    assert asked == []


@pytest.fixture
def in_this_process(tmp_path, monkeypatch):
    """Lets ``worker.work`` run here: it changes the folder, ``sys.argv``, ``sys.path`` and a signal handler."""
    import signal
    import sys
    monkeypatch.setattr(runtime, "_stopped", threading.Event())
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(sys, "argv", sys.argv)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)


def test_a_file_beside_the_script_does_not_replace_a_hermes_module(tmp_path, in_this_process, monkeypatch):
    import sys
    from agent.swarm import worker
    from agent.swarm.runs import create
    monkeypatch.delitem(sys.modules, "cron", raising=False)
    (tmp_path / "cron.py").write_text("raise RuntimeError('the wrong one')", encoding="utf-8")
    (tmp_path / "my_helper.py").write_text("name = 'mine'", encoding="utf-8")
    source = tmp_path / "audit.py"
    source.write_text("import cron, my_helper\nprint(my_helper.name)", encoding="utf-8")
    run = create(source, [], str(tmp_path))
    worker.work(run)
    assert run.state()["state"] == "done", run.state()
    assert "mine" in (run.folder / "output.txt").read_text(encoding="utf-8-sig")


def test_a_stop_during_the_start_survives_it_and_the_script_never_runs(tmp_path, in_this_process, monkeypatch):
    from agent.swarm import worker
    from agent.swarm.runs import create
    source = tmp_path / "audit.py"
    source.write_text("open('ran', 'w').close()", encoding="utf-8")
    run = create(source, [], str(tmp_path))
    run.stop_file.touch()
    _launched(monkeypatch, run)
    worker.work(run)
    assert run.state()["state"] == "stopped"
    assert not (tmp_path / "ran").exists()


def test_stop_reports_a_run_that_is_still_starting(tmp_path, monkeypatch, capsys):
    from agent.swarm.runs import create
    from hermes_cli.swarm_verbs import stop as verb
    monkeypatch.setattr(verb, "_GRACE_S", 0.3)
    run = create(tmp_path / "audit.py", [], str(tmp_path))
    assert verb.stop(type("Args", (), {"id": run.id})) == 1
    assert f"hermes swarm status {run.id}" in capsys.readouterr().err
    assert run.stop_file.exists()


@pytest.fixture
def stopped_run(tmp_path, monkeypatch):
    """A run that was stopped, and ``resume()`` for it; its process is replaced by *on_launch*."""
    from agent.swarm.runs import create
    from hermes_cli.swarm_verbs import resume as verb
    source, folder = tmp_path / "audit.py", tmp_path / "tree"
    source.write_text("pass", encoding="utf-8")
    folder.mkdir()
    run = create(source, [], str(folder))
    run.set_state("stopped")
    run.stop_file.touch()
    run_args = type("Args", (), {"id": run.id, "wait": False, "skip_pilot": False})
    launches = []

    def launch(_run, **_):
        launches.append(run.stop_file.exists())
        on_launch()
        return True

    on_launch = lambda: None
    monkeypatch.setattr(verb, "launch", launch)

    def resume(during=lambda: None):
        nonlocal on_launch
        on_launch = during
        return verb.resume(run_args)

    resume.run, resume.folder, resume.launches = run, folder, launches
    return resume


def test_a_second_resume_at_the_same_moment_is_refused(stopped_run):
    second = []
    assert stopped_run(during=lambda: second.append(stopped_run()) if not second else None) == 0
    assert second == [1]
    assert stopped_run.launches == [False]  # started once, and without the stop of the last attempt
    assert stopped_run() == 0  # free again afterwards


def test_a_resume_without_its_folder_says_so_and_changes_nothing(stopped_run, capsys):
    stopped_run.folder.rmdir()
    assert stopped_run() == 1
    assert str(stopped_run.folder) in capsys.readouterr().err
    assert stopped_run.launches == [] and stopped_run.run.state()["state"] == "stopped"


def test_the_runs_own_process_cannot_be_started_by_a_subagent(stopped_run, monkeypatch):
    from agent.swarm import worker
    from hermes_cli.swarm_verbs import work as verb
    monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", "1")
    monkeypatch.setattr(worker, "work", lambda *_a, **_k: pytest.fail("ran"))
    assert verb.work(type("Args", (), {"id": stopped_run.run.id, "skip_pilot": False})) == 1


def test_an_answer_arrives_when_transcript_paths_are_hidden(model, tmp_path, monkeypatch):
    """As with a Docker terminal and ``container_persistent: false``."""
    from agent.subagents import batch
    monkeypatch.setattr(batch, "show_transcript_paths", lambda: False)
    model.reply = lambda _messages: {"role": "assistant", "content": '{"found": 3}'}
    run = runtime.run_agent("count", schema={"type": "object"}, cwd=tmp_path)
    assert run.data == {"found": 3}


def test_a_resumed_run_follows_only_the_limits_it_was_started_with():
    webhook, cron = {"HERMES_SESSION_PLATFORM": "webhook"}, {"HERMES_CRON_SESSION": "1"}

    def resumed(place, saved):
        return host.approval_limits(host.process_env(host.with_saved_limits(place, saved)))

    assert resumed(cron, webhook) == webhook
    assert resumed(webhook, cron) == cron
    assert resumed(cron, {}) == cron  # a person's run gains nothing from who resumes it, and loses no limit
