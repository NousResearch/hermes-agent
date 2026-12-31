"""Remote session kernels (tools/code_kernel_remote.py) — hermes-agent#96873.

These tests drive execute_in_remote_kernel against a scripted fake env that
implements the same contract as docker/ssh/modal envs (run-to-completion
execute()), with canned outputs for the spawn/liveness/cell round-trips.
The REAL end-to-end behavior (actual detached processes, real files, real
kill) was verified live on Windows against a bash-backed env; these tests
pin the host-side protocol logic: spawn parsing, liveness handling,
state_lost/state_reset reporting, fail-open, and owner isolation.
"""
import json
import os
import sys
import time
import unittest

import pytest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from tools.code_kernel_remote import (
    _REMOTE_KERNELS,
    RemoteKernel,
    execute_in_remote_kernel,
    shutdown_all_remote_kernels,
    shutdown_remote_kernels_for_owner,
)


class ScriptedEnv:
    """Contract-faithful fake: answers env.execute() from a script table.

    Handlers are (substring, callable) pairs checked in order; the callable
    receives the command and returns the result dict.
    """

    def __init__(self, handlers):
        self.handlers = handlers
        self.commands = []
        self.stdin_payloads = []

    def get_temp_dir(self):
        return "/tmp"

    def execute(self, command, cwd=None, timeout=None, stdin_data=None):
        self.commands.append(command)
        self.stdin_payloads.append(stdin_data)
        for needle, handler in self.handlers:
            if needle in command:
                return handler(command)
        return {"output": "", "returncode": 0}


def _spawn_ok_handlers(cell_results):
    """Handlers for a healthy kernel: spawn returns PID, liveness ALIVE,
    cat of a cell result file returns the next canned payload."""
    results = list(cell_results)

    def cat_handler(command):
        if results:
            return {"output": json.dumps(results.pop(0)), "returncode": 0}
        return {"output": "", "returncode": 0}

    return [
        ("nohup", lambda c: {"output": "PID:4242\n", "returncode": 0}),
        ("kill -0", lambda c: {"output": "ALIVE\n", "returncode": 0}),
        ("cat ", cat_handler),
    ]


def _cell(status="ok", stdout="", execution_count=1, **kw):
    payload = {
        "id": "000001", "status": status, "stdout": stdout, "stderr": "",
        "stdout_clipped": False, "stderr_clipped": False, "traceback": "",
        "execution_count": execution_count,
    }
    payload.update(kw)
    return payload


def _run(env, code="print(1)", *, task="t1", reset=False, timeout=10,
         tools=frozenset({"read_file"})):
    return execute_in_remote_kernel(
        code, env=env, env_type="ssh", task_env_id=task,
        sandbox_tools=tools, timeout=timeout,
        max_tool_calls=5, reset=reset,
    )


class RemoteKernelBase(unittest.TestCase):
    def setUp(self):
        shutdown_all_remote_kernels()
        # No approval session key in tests → owner falls back to task id,
        # which is exactly the isolation-by-key behavior under test.
        self._ship = patch("tools.code_execution_tool._remote_write")
        self._ship.start()
        self._kernel_ship = patch("tools.code_kernel_remote._remote_write")
        self._kernel_ship.start()
        self._poll = patch(
            "tools.code_execution_tool._rpc_poll_loop",
        )
        self._poll.start()

    def tearDown(self):
        self._ship.stop()
        self._kernel_ship.stop()
        self._poll.stop()
        shutdown_all_remote_kernels()


class TestSpawnAndReuse(RemoteKernelBase):
    def test_first_call_spawns_second_reuses(self):
        healthy = _spawn_ok_handlers(
            [_cell(stdout="one\n"), _cell(stdout="two\n", execution_count=2)],
        )

        def route(command):
            if command.startswith("rm -f") and "cell_res_" in command:
                raise ConnectionError("ssh dropped after the cell ran")
            for needle, handler in healthy:
                if needle in command:
                    return handler(command)
            return {"output": "", "returncode": 0}

        # The result-file cleanup is best-effort: a transport drop after the
        # cell ran must not surface (the caller would re-run the cell per-call).
        env = ScriptedEnv([("", route)])
        first = _run(env)
        self.assertEqual(first["status"], "success", first)
        self.assertFalse(first["kernel"]["reused"])
        second = _run(env)
        self.assertTrue(second["kernel"]["reused"])
        self.assertEqual(second["kernel"]["execution_count"], 2)
        # Exactly one spawn happened.
        self.assertEqual(
            sum(1 for c in env.commands if "nohup" in c), 1,
        )

    def test_spawn_failure_fails_open(self):
        env = ScriptedEnv([
            ("nohup", lambda c: {"output": "sh: cannot fork\n", "returncode": 1}),
        ])
        self.assertIsNone(_run(env))
        self.assertEqual(len(_REMOTE_KERNELS), 0)

    def test_reset_kills_and_respawns(self):
        env = ScriptedEnv(_spawn_ok_handlers([_cell(), _cell()]))
        _run(env)
        result = _run(env, reset=True)
        self.assertTrue(result["kernel"].get("state_reset"))
        self.assertFalse(result["kernel"]["reused"])
        self.assertEqual(sum(1 for c in env.commands if "nohup" in c), 2)


class TestDeathDetection(RemoteKernelBase):
    def test_dead_kernel_is_reported_and_respawned(self):
        env = ScriptedEnv(_spawn_ok_handlers([_cell(), _cell()]))
        _run(env)
        # Flip liveness to dead for the next probe only.
        original = env.handlers
        env.handlers = [("kill -0", lambda c: {"output": "", "returncode": 1})] \
            + [h for h in original if h[0] != "kill -0"]
        # Restore ALIVE after the respawn's own probe would run: the spawn
        # path probes liveness once — make the dead answer one-shot.
        state = {"dead_probes": 0}

        def flaky_liveness(command):
            state["dead_probes"] += 1
            if state["dead_probes"] == 1:
                return {"output": "", "returncode": 1}
            return {"output": "ALIVE\n", "returncode": 0}

        env.handlers = [("kill -0", flaky_liveness)] + \
            [h for h in original if h[0] != "kill -0"]
        result = _run(env)
        self.assertEqual(result["status"], "success", result)
        self.assertTrue(result["kernel"].get("state_lost"))
        self.assertIn("state from earlier calls was lost",
                      result["kernel"].get("note", ""))

    def test_cell_timeout_kills_kernel_and_reports(self):
        # cat never returns a result file → cell deadline expires.
        env = ScriptedEnv([
            ("nohup", lambda c: {"output": "PID:77\n", "returncode": 0}),
            ("kill -0", lambda c: {"output": "ALIVE\n", "returncode": 0}),
            ("cell_live_output", lambda c: {"output": "item 7 sent\n", "returncode": 0}),
            ("cat ", lambda c: {"output": "", "returncode": 0}),
        ])
        result = _run(env, timeout=2)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["stdout"], "item 7 sent\n")
        read = next(c for c in env.commands if "cell_live_output" in c)
        self.assertLess(read.index("kill 77"), read.index("cell_live_output"))  # stopped before the slow read
        self.assertTrue(result["kernel"]["state_lost"])
        self.assertEqual(len(_REMOTE_KERNELS), 0)
        # The kernel was actually killed on the remote.
        self.assertTrue(any("kill " in c for c in env.commands))


class TestOwnershipIsolation(RemoteKernelBase):
    def test_changed_tool_set_spawns_kernel_with_fresh_stubs(self):
        env = ScriptedEnv(_spawn_ok_handlers([_cell(), _cell()]))
        _run(env, tools=frozenset({"read_file"}))
        _run(env, tools=frozenset({"web_search"}))

        self.assertEqual(len(_REMOTE_KERNELS), 2)
        self.assertEqual(sum(1 for c in env.commands if "nohup" in c), 2)
        keyed_tool_sets = {key[-1] for key in _REMOTE_KERNELS}
        self.assertEqual(
            keyed_tool_sets,
            {("read_file",), ("web_search",)},
        )

    def test_delegated_children_get_their_own_remote_kernels(self):
        """Same invariant as local (#94647 review fix): the child context
        qualifier must key a DIFFERENT remote kernel."""
        from agent.delegation_context import delegated_child_context

        env = ScriptedEnv(_spawn_ok_handlers([_cell(), _cell()]))
        _run(env, task="conv")
        with delegated_child_context("child-9"):
            _run(env, task="conv")
        # Two distinct kernels, two spawns.
        self.assertEqual(len(_REMOTE_KERNELS), 2)
        self.assertEqual(sum(1 for c in env.commands if "nohup" in c), 2)

    def test_one_session_id_in_two_profiles_is_two_remote_kernels(self):
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        env = ScriptedEnv(_spawn_ok_handlers([_cell(), _cell(), _cell()]))
        reused = []
        for home in ("/profiles/a", "/profiles/b", "/profiles/a"):
            token = set_hermes_home_override(home)
            try:
                reused.append(_run(env, task="same-id")["kernel"]["reused"])
            finally:
                reset_hermes_home_override(token)
        self.assertEqual(reused, [False, False, True])
        shutdown_remote_kernels_for_owner("same-id")
        self.assertEqual(len(_REMOTE_KERNELS), 0)

    def test_owner_disposal_reaps_only_that_owner(self):
        env = ScriptedEnv(_spawn_ok_handlers([_cell(), _cell()]))
        _run(env, task="owner-a")
        _run(env, task="owner-b")
        self.assertEqual(len(_REMOTE_KERNELS), 2)
        shutdown_remote_kernels_for_owner("owner-a")
        self.assertEqual(len(_REMOTE_KERNELS), 1)
        remaining_owner = next(iter(_REMOTE_KERNELS))[0]
        self.assertEqual(remaining_owner, "owner-b")


class TestIdleReapAndCapEviction(RemoteKernelBase):
    """Unlike local session kernels, remote kernels had no idle-reap or
    process-wide cap: _REMOTE_KERNELS grew one entry per distinct
    (owner, env_type, task_env_id) that was never revisited, for the life
    of the gateway process."""

    def test_idle_expired_kernel_is_reaped_on_next_call(self):
        env = ScriptedEnv(_spawn_ok_handlers([_cell(), _cell()]))
        execute_in_remote_kernel(
            "print(1)", env=env, env_type="ssh", task_env_id="stale",
            sandbox_tools=frozenset(), timeout=10, max_tool_calls=5,
            reset=False, idle_exit=1800,
        )
        self.assertEqual(len(_REMOTE_KERNELS), 1)
        # Backdate the kernel's last_used past the idle window — simulates
        # a key that is never revisited again.
        for kernel in _REMOTE_KERNELS.values():
            kernel.last_used -= 2000
        # A call for a DIFFERENT key must reap the stale entry on entry,
        # without ever touching or reviving it.
        execute_in_remote_kernel(
            "print(1)", env=env, env_type="ssh", task_env_id="fresh",
            sandbox_tools=frozenset(), timeout=10, max_tool_calls=5,
            reset=False, idle_exit=1800,
        )
        owners = {key[0] for key in _REMOTE_KERNELS}
        self.assertNotIn("stale", owners)
        self.assertIn("fresh", owners)

    def test_over_cap_evicts_least_recently_used(self):
        with patch("tools.code_kernel._lifecycle_limits", return_value=(2, 1800)):
            env = ScriptedEnv(_spawn_ok_handlers([_cell() for _ in range(10)]))
            for i in range(3):
                execute_in_remote_kernel(
                    "print(1)", env=env, env_type="ssh", task_env_id=f"owner-{i}",
                    sandbox_tools=frozenset(), timeout=10, max_tool_calls=5,
                    reset=False, idle_exit=1800,
                )
            self.assertEqual(len(_REMOTE_KERNELS), 2)
            owners = {key[0] for key in _REMOTE_KERNELS}
            self.assertNotIn("owner-0", owners)
            self.assertIn("owner-1", owners)
            self.assertIn("owner-2", owners)

    def test_evicted_and_reaped_owners_are_told_their_state_was_lost(self):
        def call(owner):
            return execute_in_remote_kernel(
                "print(1)", env=env, env_type="ssh", task_env_id=owner,
                sandbox_tools=frozenset(), timeout=10, max_tool_calls=5,
                reset=False, idle_exit=1800,
            )

        with patch("tools.code_kernel._lifecycle_limits", return_value=(2, 1800)):
            env = ScriptedEnv(_spawn_ok_handlers([_cell() for _ in range(10)]))
            for i in range(3):
                call(f"owner-{i}")
            evicted = call("owner-0")
            again = call("owner-0")
            for kernel in _REMOTE_KERNELS.values():
                if kernel.owner == "owner-2":
                    kernel.last_used -= 2000
            call("owner-0")  # sweeps owner-2 on entry
            reaped = call("owner-2")
        self.assertTrue(evicted["kernel"].get("state_lost"), evicted["kernel"])
        self.assertFalse(evicted["kernel"]["reused"])
        self.assertIn("max_session_kernels", evicted["kernel"]["note"])
        self.assertNotIn("state_lost", again["kernel"])
        self.assertTrue(reaped["kernel"].get("state_lost"), reaped["kernel"])
        self.assertIn("kernel_idle_timeout", reaped["kernel"]["note"])

    def _evict_owner_0(self, env):
        with patch("tools.code_kernel._lifecycle_limits", return_value=(1, 1800)):
            _run(env, task="owner-0")
            _run(env, task="owner-1")
        self.assertNotIn("owner-0", {key[0] for key in _REMOTE_KERNELS})

    def test_eviction_skips_kernels_with_a_running_cell(self):
        """Cap eviction must never kill a kernel mid-cell (the local-kernel
        race from hermes-agent#101861): a busy kernel stays put and a
        settled one goes instead, even if the busy one is older."""
        import threading

        gate = threading.Event()

        def slow_cat(command):
            gate.wait(10)
            return {"output": json.dumps(_cell()), "returncode": 0}

        busy_env = ScriptedEnv([
            ("nohup", lambda c: {"output": "PID:4242\n", "returncode": 0}),
            ("kill -0", lambda c: {"output": "ALIVE\n", "returncode": 0}),
            ("cat ", slow_cat),
        ])
        with patch("tools.code_kernel._lifecycle_limits", return_value=(1, 1800)):
            worker = threading.Thread(target=_run, args=(busy_env,), kwargs={"task": "busy"})
            worker.start()
            # Snapshot: the worker thread inserts into the registry concurrently and a live
            # dict iteration raises "dictionary changed size during iteration".
            while not any(k.attached for k in list(_REMOTE_KERNELS.values())):
                time.sleep(0.005)
            env = ScriptedEnv(_spawn_ok_handlers([_cell()]))
            _run(env, task="settled")
            owners = {key[0] for key in _REMOTE_KERNELS}
            self.assertIn("busy", owners)
            gate.set()
            worker.join(10)
        self.assertFalse(any("kill 4242" in c for c in busy_env.commands))


class TestDispatchIntegration(unittest.TestCase):
    """_execute_remote prefers the kernel and falls open to per-call."""

    def test_execute_remote_uses_kernel_result(self):
        from tools.code_execution_tool import _execute_remote

        fake = {
            "status": "success", "stdout": "kernel says hi\n", "stderr": "",
            "traceback": "", "tool_calls_made": 0,
            "kernel": {"reused": True, "remote": True, "execution_count": 3},
        }
        env = ScriptedEnv([
            ("command -v python3", lambda c: {"output": "OK\n", "returncode": 0}),
        ])
        with patch("tools.code_execution_tool._load_config",
                   return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env",
                   return_value=(env, "ssh")), \
             patch("tools.code_kernel_remote.execute_in_remote_kernel",
                   return_value=fake):
            result = json.loads(_execute_remote("print()", "t", ["read_file"]))
        self.assertEqual(result["status"], "success")
        self.assertIn("kernel says hi", result["output"])
        self.assertEqual(result["kernel"]["execution_count"], 3)

    def test_execute_remote_falls_open_to_per_call(self):
        from tools.code_execution_tool import _execute_remote
        from unittest.mock import MagicMock

        env = ScriptedEnv([
            ("command -v python3", lambda c: {"output": "OK\n", "returncode": 0}),
            ("python3 script.py", lambda c: {"output": "per-call ran\n",
                                             "returncode": 0}),
        ])
        with patch("tools.code_execution_tool._load_config",
                   return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env",
                   return_value=(env, "ssh")), \
             patch("tools.code_kernel_remote.execute_in_remote_kernel",
                   return_value=None), \
             patch("tools.code_execution_tool._remote_write"), \
             patch("tools.code_execution_tool.threading.Thread",
                   return_value=MagicMock()):
            result = json.loads(_execute_remote("print()", "t", ["read_file"]))
        self.assertEqual(result["status"], "success")
        self.assertIn("per-call ran", result["output"])


class TestSharedHostLockdown(RemoteKernelBase):
    """Shared-host hardening: the kernel dir lives under a shared temp dir, so
    every dir must be owner-only, every remote write owner-only, and the RPC
    token must travel in a sourced env file rather than a ps-visible argv."""

    def test_spawn_locks_down_dirs_and_hides_token(self):
        self._ship.stop()  # let the real ship commands reach env.commands
        self._kernel_ship.stop()
        env = ScriptedEnv(_spawn_ok_handlers([_cell(stdout="hi\n")]))
        result = _run(env)
        self.assertEqual(result["status"], "success", result)
        kernel = next(iter(_REMOTE_KERNELS.values()))
        # The token never rides a command line: a remote shell's argv is
        # world-readable via ps for the command's whole lifetime.
        self.assertFalse(
            any(kernel.rpc_token in c for c in env.commands),
            "rpc token appeared in a remote command line")
        spawn_cmd = next(c for c in env.commands if "nohup" in c)
        self.assertNotIn("HERMES_RPC_TOKEN=", spawn_cmd)
        mkdir_cmd = next(c for c in env.commands if "mkdir -p" in c)
        if sys.platform != "win32":
            # Behaviour, not command text: replay the recorded dir setup
            # through a real shell under a private temp root; every dir under
            # the shared temp dir must come out owner-only.
            import shutil
            import subprocess
            import tempfile
            root = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, root, True)
            local = root + kernel.kernel_dir
            r = subprocess.run(["bash", "-c", mkdir_cmd.replace(kernel.kernel_dir, local)],
                               capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 0, r.stderr)
            for d in (local, f"{local}/cells", f"{local}/rpc"):
                self.assertEqual(os.stat(d).st_mode & 0o777, 0o700, d)
        # Ships write owner-only and carry the base64 as stdin_data, so it
        # (which decodes to the token for kernel.env) never enters argv.
        ship_cmds = [c for c in env.commands if "base64 -d" in c]
        self.assertTrue(any("kernel.env" in c for c in ship_cmds))
        import base64
        env_ship = next(p for p, c in zip(env.stdin_payloads, env.commands)
                        if p and "kernel.env" in c)
        env_content = base64.b64decode(env_ship).decode()
        self.assertIn(f"HERMES_RPC_TOKEN={kernel.rpc_token}", env_content)
        # Fail closed on a failed cell ship: the checked write raises and the
        # kernel is evicted, so the next call cannot reuse a kernel whose
        # state silently missed this cell.
        env.handlers.insert(0, ("cell_req_", lambda c: {"output": "ENOSPC", "returncode": 1}))
        with self.assertRaises(RuntimeError):
            _run(env, timeout=1)
        self.assertEqual(len(_REMOTE_KERNELS), 0)
        # Fail closed on a failed dir setup: nothing (env file, runner) is
        # shipped into a dir that may still be missing or permissive.
        env = ScriptedEnv([("mkdir -p", lambda c: {"output": "EACCES", "returncode": 1})]
                          + _spawn_ok_handlers([_cell()]))
        self.assertIsNone(_run(env))
        self.assertFalse(any("base64 -d" in c for c in env.commands), env.commands)


@pytest.mark.platforms("posix")
class TestRemotePerCallSpillE2E(RemoteKernelBase):
    """Real-transport end-to-end for the stdout spill emitter: LocalEnvironment is
    a real local bash transport, so _run_remote_per_call exercises the actual
    ship/execute/capture pipeline a remote backend uses."""

    def test_per_call_stdout_spill_is_sanitized_on_real_fs(self):
        """A remote script's oversized stdout spills to cache/exec, and the
        on-disk file must carry the same redaction and ANSI strip the inline
        result got; the warning sends the model to read it."""
        self._ship.stop()
        self._kernel_ship.stop()
        self._poll.stop()
        from terminal_backends.local import LocalEnvironment
        from tools.code_execution_tool import _run_remote_per_call
        env = LocalEnvironment(cwd="/", timeout=60)
        secret = "ghp_" + "0123456789abcdef"
        code = ("import sys\n"
                f"sys.stdout.write('\\x1b[31m{secret}\\x1b[0m\\n' "
                "+ 'x' * 80_000 + '\\nTAIL\\n')\n")
        out = json.loads(_run_remote_per_call(
            env, "local", code, "t-e2e-spill", frozenset(),
            timeout=60, max_tool_calls=5, exec_start=time.monotonic()))
        self.assertEqual(out["status"], "success", out)
        self.assertNotIn(secret, out["output"])  # inline copy is masked
        spill = out.get("stdout_spill_path", "")
        self.assertTrue(spill, out)
        with open(spill, encoding="utf-8") as f:
            body = f.read()
        from agent.redact import redact_sensitive_text
        self.assertNotIn(secret, body)
        # Masked remnant proves the pipeline ran; derive it so the mask format is not frozen.
        self.assertIn(redact_sensitive_text(secret, code_file=True), body)
        self.assertNotIn("\x1b[", body)
        self.assertEqual(os.stat(spill).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(os.path.dirname(spill)).st_mode & 0o777, 0o700)


class TestAcquireRace(RemoteKernelBase):
    """Two concurrent first-time acquires on the same key must not both keep a
    spawned kernel: the loser tears its duplicate down and falls open to a
    stateless per-call run rather than sharing the winner's kernel."""

    def test_concurrent_first_acquire_registers_one_and_kills_loser(self):
        import itertools
        import threading
        import tools.code_kernel_remote as ckr

        env = ScriptedEnv([])
        barrier = threading.Barrier(2, timeout=10)
        spawned = []
        dirs = itertools.count()

        def fake_spawn(*a, **kw):
            barrier.wait()                    # both racers reach spawn before either registers
            kernel = RemoteKernel(env=env, env_type="ssh",
                                  kernel_dir=f"/tmp/rk{next(dirs)}",
                                  pid="4242", rpc_token="t", owner="o")
            spawned.append(kernel)
            return kernel

        results, errors = [], []

        def race():
            try:
                results.append(ckr._acquire_remote_kernel(
                    env, "ssh", "owner", "t1", frozenset({"read_file"}),
                    reset=False, idle_exit=900))
            except Exception as exc:
                errors.append(exc)

        with patch.object(ckr, "_spawn_remote_kernel", side_effect=fake_spawn):
            threads = [threading.Thread(target=race, daemon=True) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(15)
            for t in threads:
                self.assertFalse(t.is_alive())

        self.assertEqual(errors, [])
        self.assertEqual(len(spawned), 2)                 # the race really happened
        kept = [r[0] for r in results if r[0] is not None]
        self.assertEqual(len(kept), 1)                    # loser fell open to per-call
        winner = kept[0]
        key = ckr._kernel_key("owner", "ssh", "t1", frozenset({"read_file"}))
        self.assertIs(_REMOTE_KERNELS[key], winner)
        loser = next(k for k in spawned if k is not winner)
        self.assertTrue(any(f"rm -rf {loser.kernel_dir}" in c for c in env.commands),
                        "loser's detached kernel_dir was never torn down")
        self.assertFalse(any(f"rm -rf {winner.kernel_dir}" in c for c in env.commands))

    def test_failed_spawn_falls_back_to_per_call(self):
        """Spawn failure returns None (caller falls open to a per-call run)."""
        import tools.code_kernel_remote as ckr

        env = ScriptedEnv([])
        with patch.object(ckr, "_spawn_remote_kernel", return_value=None):
            kernel, reused, _, _ = ckr._acquire_remote_kernel(
                env, "ssh", "owner", "t1", frozenset({"read_file"}),
                reset=False, idle_exit=900)
        self.assertIsNone(kernel)
        self.assertFalse(reused)


@pytest.mark.platforms("posix")
class TestAcquireRaceE2E(RemoteKernelBase):
    """Real-transport e2e: two concurrent same-key acquires through a real
    LocalEnvironment spawn real detached kernel_runner processes; the loser must
    kill its runner + rm -rf its kernel_dir and fall open to per-call."""

    def test_concurrent_acquire_tears_down_duplicate_on_real_transport(self):
        self._ship.stop()
        self._kernel_ship.stop()
        self._poll.stop()
        import threading
        import tools.code_kernel_remote as ckr
        from terminal_backends.local import LocalEnvironment

        env = LocalEnvironment(cwd="/", timeout=90)
        barrier = threading.Barrier(2, timeout=30)
        spawned = []
        real_spawn = ckr._spawn_remote_kernel

        def gated(*a, **kw):
            barrier.wait()   # both racers observe the empty map before either registers
            kernel = real_spawn(*a, **kw)
            if kernel is not None:
                spawned.append(kernel)
            return kernel

        results, errors = [], []

        def race():
            try:
                results.append(ckr._acquire_remote_kernel(
                    env, "local", "owner-e2e", "t-e2e-acq", frozenset(),
                    reset=False, idle_exit=120))
            except Exception as exc:
                errors.append(exc)

        with patch.object(ckr, "_spawn_remote_kernel", side_effect=gated):
            threads = [threading.Thread(target=race, daemon=True) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(90)
            for t in threads:
                self.assertFalse(t.is_alive())

        self.assertEqual(errors, [])
        self.assertEqual(len(spawned), 2)                 # the race really happened
        kept = [r[0] for r in results if r[0] is not None]
        self.assertEqual(len(kept), 1)
        winner = kept[0]
        self.assertIs(_REMOTE_KERNELS[ckr._kernel_key(
            "owner-e2e", "local", "t-e2e-acq", frozenset())], winner)
        loser = next(k for k in spawned if k is not winner)
        # The duplicate's detached runner was killed and its dir removed for real.
        self.assertFalse(os.path.exists(loser.kernel_dir))
        from tests.waiting import wait_until

        def _runner_gone():
            try:
                os.kill(int(loser.pid), 0)
            except OSError:
                return True
            return False

        wait_until(_runner_gone, timeout=10, what="loser's detached runner exit")
        self.assertTrue(os.path.isdir(winner.kernel_dir))
        self.assertTrue(winner.is_alive())


if __name__ == "__main__":
    unittest.main()
