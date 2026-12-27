"""Python shell hooks in a warm worker (agent.shell_hook_warm) answer exactly as a new process does.

Real processes, no mocks: every case runs the same script through ``_spawn`` with the warm runner
off and on and requires the same exit code, stdout, stderr and error."""

import json
import os
import sys
import textwrap
import time

import pytest

from agent import shell_hook_warm, shell_hooks
from agent.shell_hooks import spawn

PAYLOAD = json.dumps({"hook_event_name": "pre_tool_call", "tool_name": "terminal",
                      "tool_input": {"command": "echo café ☃"}, "extra": {}}, ensure_ascii=False)

CASES = {
    "json_reply": """
        import json, sys
        data = json.loads(sys.stdin.read())
        print(json.dumps({"action": "block", "message": data["tool_input"]["command"]}))
    """,
    "exit_codes": """
        import sys
        sys.stdin.read()
        print("to stdout"); print("to stderr", file=sys.stderr)
        sys.exit(2)
    """,
    "exit_message": "import sys\nsys.exit('refused: reason')\n",
    "exit_negative": "import sys\nsys.exit(-1)\n",
    "exit_none": "raise SystemExit\n",
    "uncaught": """
        def inner():
            raise ValueError("boom")
        inner()
    """,
    "non_ascii_output": """
        import sys
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        print(sys.stdin.read())
    """,
    "unencodable_output": "print('\\u2603 snowman')\n",
    "argv_env_cwd_path": """
        import json, os, sys
        print(json.dumps({"argv": sys.argv[1:], "name": __name__, "file": os.path.basename(__file__),
                          "path0": sys.path[0], "cwd": os.getcwd(), "probe": os.environ.get("WARM_PROBE")}))
    """,
    "sibling_import_state": """
        import warm_helper
        warm_helper.COUNT += 1
        print(warm_helper.COUNT)
    """,
    "newlines": "import sys\nsys.stdout.write('a\\nb\\r\\nc\\rd')\nsys.stderr.write('e\\nf')\n",
}


def _hook(path, body, *, warm=True):
    """Write a hook script; ``warm`` adds the opt-in line a script needs to run in a worker."""
    head = shell_hook_warm.WARM_MARKER + "\n" if warm else ""
    path.write_text(head + textwrap.dedent(body), encoding="utf-8")
    return path


def _spec(script, *args, timeout=30):
    command = " ".join(f'"{part}"' for part in (sys.executable, str(script), *args))
    return shell_hooks.ShellHookSpec(event="pre_tool_call", command=command, timeout=timeout)


def _fire(spec, payload=PAYLOAD):
    return {k: v for k, v in spawn.spawn_hook(spec, payload).items() if k != "elapsed_seconds"}


def _both(monkeypatch, spec, payload=PAYLOAD):
    with monkeypatch.context() as patch:
        patch.setattr(shell_hook_warm, "run", lambda *_args: None)
        cold = _fire(spec, payload)
    return cold, _fire(spec, payload)


def _idle_workers():
    return [w for idle in shell_hook_warm._pool.values() for w in idle]


@pytest.fixture(autouse=True)
def _fresh_pool():
    shell_hook_warm.shutdown()
    yield
    shell_hook_warm.shutdown()


@pytest.mark.parametrize("name", sorted(CASES))
def test_warm_run_answers_like_a_new_process(name, tmp_path, monkeypatch):
    (tmp_path / "warm_helper.py").write_text("COUNT = 0\n")
    script = _hook(tmp_path / f"{name}.py", CASES[name])
    monkeypatch.setenv("WARM_PROBE", "seen")
    spec = _spec(script, "--agent", "hermes")
    cold, warm = _both(monkeypatch, spec)
    assert warm == cold
    assert _idle_workers(), "the warm path must have run"
    # A second warm run in the same worker still matches: no state carried over from the first.
    assert _fire(spec) == cold


def test_jobs_see_their_own_environment_and_folder(tmp_path, monkeypatch):
    """Profiles differ in environment: a variable set for one job is gone for the next, in one worker."""
    script = _hook(tmp_path / "env.py", """
        import os, tempfile
        print(os.environ.get("WARM_PROBE"), os.getcwd(), tempfile.gettempdir())
    """)
    other = tmp_path / "other"
    other.mkdir()
    runs = []
    for probe, folder, tmp in (("one", tmp_path, tmp_path), (None, other, other)):
        if probe:
            monkeypatch.setenv("WARM_PROBE", probe)
        else:
            monkeypatch.delenv("WARM_PROBE")
        monkeypatch.setenv("TMPDIR", str(tmp))  # Hermes sets TMP/TEMP itself; tempfile checks TMPDIR first
        monkeypatch.chdir(folder)
        runs.append(_both(monkeypatch, _spec(script)))
    for cold, warm in runs:
        assert warm == cold
    assert runs[1][1]["stdout"].startswith(f"None {other} {other}")


def test_one_worker_serves_consecutive_hooks(tmp_path):
    script = _hook(tmp_path / "pid.py", "import os\nprint(os.getpid())\n")
    pids = {_fire(_spec(script), "{}")["stdout"] for _ in range(3)}
    assert len(pids) == 1


def test_a_script_without_the_opt_in_line_starts_the_usual_way(tmp_path):
    script = _hook(tmp_path / "plain.py", "import os\nprint(os.getpid())\n", warm=False)
    pids = {_fire(_spec(script), "{}")["stdout"] for _ in range(2)}
    assert len(pids) == 2 and not _idle_workers()


def test_a_job_that_leaves_a_thread_gets_a_fresh_worker_next(tmp_path):
    script = _hook(tmp_path / "thread.py", """
        import os, threading, time
        threading.Thread(target=time.sleep, args=(30,), daemon=True).start()
        print(os.getpid())
    """)
    first, second = (_fire(_spec(script), "{}")["stdout"] for _ in range(2))
    assert first != second and not _idle_workers()


def test_a_worker_that_fails_before_ready_falls_back_to_a_new_process(tmp_path, monkeypatch):
    broken = tmp_path / "broken_worker.py"
    broken.write_text("raise SystemExit(0)\n")  # what an interpreter older than 3.11 does at start
    monkeypatch.setattr(shell_hook_warm, "_WORKER_SCRIPT", str(broken))
    script = _hook(tmp_path / "hook.py", CASES["exit_codes"])
    cold, warm = _both(monkeypatch, _spec(script))
    assert warm == cold and warm["returncode"] == 2


def test_an_interrupted_wait_kills_the_worker(tmp_path, monkeypatch):
    script = _hook(tmp_path / "slow.py", "import time\ntime.sleep(60)\n")
    seen = []
    real_send = shell_hook_warm._Worker.send

    def send_then_interrupt(self, job):
        real_send(self, job)
        seen.append(self)
        raise KeyboardInterrupt

    monkeypatch.setattr(shell_hook_warm._Worker, "send", send_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        spawn.spawn_hook(_spec(script), "{}")
    assert seen and seen[0].proc.wait(timeout=5) is not None


def test_timeout_kills_the_worker_and_its_children(tmp_path):
    marker = tmp_path / "child-alive"
    script = _hook(tmp_path / "slow.py", f"""
        import subprocess, sys, time
        subprocess.Popen([sys.executable, "-c",
                          "import sys, time; time.sleep(4); open(sys.argv[1], 'w').close()", {str(marker)!r}])
        time.sleep(60)
    """)
    assert _fire(_spec(script, timeout=2), "{}")["timed_out"] is True
    time.sleep(5)  # health: allow HX013 -- proves the child never writes: nothing signals an absence
    assert not marker.exists(), "the hook's child outlived the timeout"
    assert _fire(_spec(script, timeout=2), "{}")["timed_out"] is True  # a new worker takes over


def test_a_fail_closed_gate_always_gets_its_own_process(tmp_path):
    script = _hook(tmp_path / "gate.py", "import os\nos.write(1, b'refused')\n")
    spec = _spec(script)
    spec.fail_closed = True
    assert _fire(spec, "{}")["stdout"] == "refused" and not _idle_workers()


def test_an_idle_worker_leaves_the_folder_it_ran_in(tmp_path, monkeypatch):
    script = _hook(tmp_path / "where.py", "import os\nprint(os.getcwd())\n")
    folder = tmp_path / "project"
    folder.mkdir()
    monkeypatch.chdir(folder)
    assert _fire(_spec(script), "{}")["stdout"].strip() == str(folder)
    monkeypatch.chdir(tmp_path)
    assert _idle_workers()
    folder.rmdir()


def test_a_runner_that_dies_mid_hook_reports_an_error_and_never_reruns_it(tmp_path):
    """os._exit breaks the opt-in promise; the hook must still run only once."""
    log = tmp_path / "runs.txt"
    script = _hook(tmp_path / "hard_exit.py", f"import os\nopen({str(log)!r}, 'a').write('x')\nos._exit(3)\n")
    result = _fire(_spec(script), "{}")
    assert result["error"] and result["returncode"] is None
    assert log.read_text() == "x", "the hook ran more than once"


def test_other_commands_start_the_usual_way(tmp_path):
    script = _hook(tmp_path / "hook.py", "print('hi')\n")
    assert shell_hook_warm._eligible([sys.executable, str(script)])
    assert not shell_hook_warm._eligible([sys.executable, "-I", str(script)])
    assert not shell_hook_warm._eligible(["python", str(script)])
    assert not shell_hook_warm._eligible([sys.executable, str(tmp_path / "gone.py")])
    assert not shell_hook_warm._eligible([os.path.join(os.path.dirname(sys.executable), "node.exe"), str(script)])


@pytest.mark.parametrize("name", ["unencodable_output", "json_reply", "non_ascii_output"])
def test_a_legacy_pipe_encoding_matches_too(name, tmp_path, monkeypatch):
    """A hook whose pipes use cp1252 (a non-UTF-8 Windows code page) fails to print a snowman the same way."""
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    script = _hook(tmp_path / f"{name}.py", CASES[name])
    cold, warm = _both(monkeypatch, _spec(script))
    assert warm == cold


@pytest.mark.parametrize("body", [
    "import sys\nprint('kept')\nsys.stdout.close()\n",
    "import os, sys\nprint('x')\nsys.stderr = open(os.devnull, 'w')\nsys.exit('lost to devnull')\n",
    "import sys\nsys.__stdout__.write('via dunder\\n')\nsys.__stderr__.write('err via dunder\\n')\n",
])
def test_scripts_that_close_or_swap_their_streams_match(body, tmp_path, monkeypatch):
    script = _hook(tmp_path / "streams.py", body)
    cold, warm = _both(monkeypatch, _spec(script))
    assert warm == cold and warm["error"] is None
    assert _fire(_spec(script)) == cold  # and the worker survived to serve the next firing


def test_each_script_gets_its_own_worker(tmp_path):
    one = _hook(tmp_path / "one.py", "import os\nprint(os.getpid())\n")
    two = _hook(tmp_path / "two.py", "import os\nprint(os.getpid())\n")
    assert _fire(_spec(one), "{}")["stdout"] != _fire(_spec(two), "{}")["stdout"]
    assert len(_idle_workers()) == 2


def test_a_compiled_extension_module_retires_the_worker(tmp_path):
    """Such a module cannot be loaded twice in one process, so the next job needs a fresh worker."""
    script = _hook(tmp_path / "ext.py", "import os, pydantic_core\nprint(os.getpid())\n")
    first, second = (_fire(_spec(script), "{}") for _ in range(2))
    assert first["returncode"] == second["returncode"] == 0, first["stderr"]
    assert first["stdout"] != second["stdout"]


def test_a_job_that_cannot_be_set_up_runs_the_usual_way(tmp_path, monkeypatch):
    """The worker cannot enter the working folder: the hook still runs exactly once, as a new process."""
    script = _hook(tmp_path / "hook.py", CASES["exit_codes"])
    monkeypatch.setattr(shell_hook_warm.os, "getcwd", lambda: str(tmp_path / "missing-folder"))
    cold, warm = _both(monkeypatch, _spec(script))
    assert warm == cold and warm["returncode"] == 2
    assert not _idle_workers()


def test_a_broken_interpreter_is_remembered(tmp_path, monkeypatch):
    broken = tmp_path / "broken_worker.py"
    broken.write_text("raise SystemExit(0)\n")
    monkeypatch.setattr(shell_hook_warm, "_WORKER_SCRIPT", str(broken))
    script = _hook(tmp_path / "hook.py", "print('ok')\n")
    starts = []
    real_init = shell_hook_warm._Worker.__init__
    monkeypatch.setattr(shell_hook_warm._Worker, "__init__", lambda self, *a: (starts.append(1), real_init(self, *a))[1])
    for _ in range(3):
        assert _fire(_spec(script), "{}")["stdout"] == "ok\n"
    assert len(starts) == 1


@pytest.mark.parametrize("body", [
    "import sys\nprint(sys.__stdin__.read())\n",
    "import sys\nsys.stdout.close()\nprint('after close')\n",
    "class Noisy:\n    def __del__(self):\n        print('finalized')\nNoisy.me = Noisy()\nprint('hi')\n",
])
def test_stdin_dunder_closed_streams_and_finalizers_match(body, tmp_path, monkeypatch):
    script = _hook(tmp_path / "edge.py", body)
    cold, warm = _both(monkeypatch, _spec(script))
    assert warm == cold


def test_a_script_that_retires_its_worker_then_starts_the_usual_way(tmp_path, monkeypatch):
    script = _hook(tmp_path / "logs.py", "import logging, os\nlogging.basicConfig()\nprint(os.getpid())\n")
    starts = []
    real_init = shell_hook_warm._Worker.__init__
    monkeypatch.setattr(shell_hook_warm._Worker, "__init__", lambda self, *a: (starts.append(1), real_init(self, *a))[1])
    outputs = [_fire(_spec(script), "{}") for _ in range(3)]
    assert all(o["returncode"] == 0 for o in outputs) and len(starts) == 1


def test_a_worker_that_writes_junk_before_ready_falls_back(tmp_path, monkeypatch):
    junk = tmp_path / "junk_worker.py"
    junk.write_text("print('not json', flush=True)\nimport time\ntime.sleep(30)\n")
    monkeypatch.setattr(shell_hook_warm, "_WORKER_SCRIPT", str(junk))
    script = _hook(tmp_path / "hook.py", CASES["exit_codes"])
    cold, warm = _both(monkeypatch, _spec(script))
    assert warm == cold and warm["returncode"] == 2


def test_a_retired_worker_exits_even_with_a_thread_still_running(tmp_path, monkeypatch):
    script = _hook(tmp_path / "busy.py", "import threading, time\nthreading.Thread(target=time.sleep, args=(60,)).start()\n")
    workers = []
    real_init = shell_hook_warm._Worker.__init__
    monkeypatch.setattr(shell_hook_warm._Worker, "__init__", lambda self, *a: (workers.append(self), real_init(self, *a))[1])
    assert _fire(_spec(script), "{}")["returncode"] == 0
    assert workers[0].proc.wait(timeout=5) == 0


def test_a_module_a_finalizer_imports_back_is_dropped_too(tmp_path):
    (tmp_path / "counter.py").write_text("N = 0\n")
    script = _hook(tmp_path / "fin.py", """
        import counter
        counter.N += 1
        print(counter.N)
        class Late:
            def __del__(self):
                import counter
                counter.N += 100
        Late.me = Late()
    """)
    assert [_fire(_spec(script), "{}")["stdout"] for _ in range(3)] == ["1\n"] * 3
