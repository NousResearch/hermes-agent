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


class TestConcurrentCellsSerialize(RemoteKernelBase):
    """Cells on one remote kernel must serialize exactly like the local path
    (SessionKernel.lock): concurrent execute_code calls in one turn attach to
    the same kernel, and without a per-kernel lock they race cell_seq minting
    (same cell_req_NNNNNN.json, one request clobbered, both pollers on one
    cell_res file -> loser times out and the kernel is killed) and let one
    cell's `rm -f req_* res_*` cleanup delete a sibling's in-flight tool RPC."""

    def _kernel_dir_of(self, command):
        import re
        match = re.search(r"hermes_rkernel_\w+", command)
        return match.group(0) if match else None

    def _spy_cell_ships(self, dispatched):
        """Record every path the kernel module writes through _remote_write."""
        def ship_spy(_env, path, _content, *args, **kwargs):
            dispatched.append(path)
        self._kernel_ship.stop()
        self._kernel_ship = patch(
            "tools.code_kernel_remote._remote_write", side_effect=ship_spy,
        )
        self._kernel_ship.start()

    def _signal_lock_waits(self, waited):
        """Wrap the live kernel's cell lock so a waiter signals before blocking.
        Lets a test know deterministically that the second call reached the
        lock instead of guessing with a delay."""
        kernel = next(iter(_REMOTE_KERNELS.values()))

        class _SignalingLock:
            def __init__(self, inner):
                self._inner = inner

            def acquire(self, *args, **kwargs):
                waited.set()
                return self._inner.acquire(*args, **kwargs)

            def release(self):
                return self._inner.release()

        kernel.lock = _SignalingLock(kernel.lock)
        return kernel

    def _await_poll(self, env, needle="cell_res_"):
        """Spin until the env sees a cell_res poll command; fail rather than
        hang the suite if a regression stops the first cell from polling."""
        deadline = time.monotonic() + 10
        while not any(needle in c for c in env.commands):
            self.assertLess(time.monotonic(), deadline, "first cell never polled")
            time.sleep(0.005)

    def test_second_cell_waits_for_first_to_settle(self):
        import threading

        gate = threading.Event()
        dispatched = []  # cell seqs whose request ship started
        finished = []

        def cat_handler(command):
            # Cell 1's poll stalls until released; cell 2 returns at once.
            if "cell_res_000001" in command:
                gate.wait(10)
            return {"output": json.dumps(_cell()), "returncode": 0}

        env = ScriptedEnv([
            ("nohup", lambda c: {"output": "PID:4242\n", "returncode": 0}),
            ("kill -0", lambda c: {"output": "ALIVE\n", "returncode": 0}),
            ("cat ", cat_handler),
        ])

        self._spy_cell_ships(dispatched)

        t1 = threading.Thread(target=lambda: finished.append(_run(env)))
        t1.start()
        # Wait until cell 1 is mid-flight: its res_000001 poll is parked on the gate.
        self._await_poll(env)
        second_waiting = threading.Event()
        self._signal_lock_waits(second_waiting)
        t2 = threading.Thread(target=lambda: finished.append(_run(env)))
        t2.start()
        # Serialization: while cell 1 is still blocked, cell 2 must wait on the
        # kernel lock and not ship its request file (or finish) yet.
        self.assertTrue(second_waiting.wait(10), "second cell never waited on the kernel lock")
        self.assertTrue(t2.is_alive(), "second cell ran concurrently with the first")
        self.assertEqual(
            len([p for p in dispatched if "cell_req_" in p]), 1,
            "queued cell shipped its request while the first was still running")
        gate.set()
        t1.join(10)
        t2.join(10)
        self.assertFalse(t1.is_alive() or t2.is_alive())
        # BOTH cells ran on the kernel, with DISTINCT request seqs — a queued
        # cell that wrongly fell open would ship nothing and pass a mere
        # distinctness check.
        self.assertEqual(len(finished), 2)
        for result in finished:
            self.assertEqual(result["status"], "success", result)
        reqs = [p for p in dispatched if "cell_req_" in p]
        self.assertEqual(len(reqs), 2)
        self.assertEqual(len(set(reqs)), 2)

    def test_concurrent_first_calls_spawn_one_kernel(self):
        """Two calls racing on a cold key must share ONE spawned runner.

        The per-key acquisition lock closes the check-then-spawn gap in
        _acquire_remote_kernel: previously both calls saw no registry entry and
        both spawned, and the second registration overwrote the first, leaving
        the first runner alive but unreachable (and unkillable by its owner)."""
        import threading
        from tools import code_kernel_remote

        spawn_started, release_spawn = threading.Event(), threading.Event()
        second_queued = threading.Event()
        finished = []

        real_acquire_lock = code_kernel_remote._acquire_lock
        acquisitions = []

        def spy_acquire_lock(key):
            lock = real_acquire_lock(key)
            acquisitions.append(threading.get_ident())
            if len(acquisitions) == 2:
                second_queued.set()
            return lock

        def spawn_handler(command):
            spawn_started.set()
            release_spawn.wait(10)
            return {"output": "PID:4242\n", "returncode": 0}

        env = ScriptedEnv([
            ("nohup", spawn_handler),
            ("kill -0", lambda c: {"output": "ALIVE\n", "returncode": 0}),
            ("cat ", lambda c: {"output": json.dumps(_cell()), "returncode": 0}),
        ])

        with patch("tools.code_kernel_remote._acquire_lock", side_effect=spy_acquire_lock):
            t1 = threading.Thread(target=lambda: finished.append(_run(env)))
            t1.start()
            self.assertTrue(spawn_started.wait(10), "first call never started spawning")
            t2 = threading.Thread(target=lambda: finished.append(_run(env)))
            t2.start()
            self.assertTrue(second_queued.wait(10), "second call never reached acquisition")
            release_spawn.set()
            t1.join(10)
            t2.join(10)
        self.assertFalse(t1.is_alive() or t2.is_alive())
        self.assertEqual(sum(1 for c in env.commands if "nohup" in c), 1,
                         "two cold calls spawned two remote runners")
        self.assertEqual(len(_REMOTE_KERNELS), 1, "two cold calls registered two kernels")
        self.assertEqual([r["status"] for r in finished], ["success", "success"])
        self.assertEqual(sorted(r["kernel"]["reused"] for r in finished), [False, True])

    def test_cell_queued_on_discarded_kernel_respawns(self):
        """A cell that queued behind one which timed out must not run on the
        discarded (killed) kernel and must not silently degrade to stateless
        per-call either — it re-acquires, respawns a fresh kernel, and runs
        there (the "next call starts a fresh kernel" note made true early)."""
        import threading

        dispatched = []
        dirs = []  # kernel dirs in first-seen order; dir 0 is the kernel under test

        def cat_handler(command):
            d = self._kernel_dir_of(command)
            if d and d not in dirs:
                dirs.append(d)
            # Kernel 1's cell never gets a result (times out and kills it); a
            # respawned kernel's res answers instantly.
            if dirs and d == dirs[0]:
                return {"output": "", "returncode": 0}
            return {"output": json.dumps(_cell()), "returncode": 0}

        env = ScriptedEnv([
            ("nohup", lambda c: {"output": "PID:4242\n", "returncode": 0}),
            ("kill -0", lambda c: {"output": "ALIVE\n", "returncode": 0}),
            ("cat ", cat_handler),
        ])

        self._spy_cell_ships(dispatched)

        done = {}
        t1 = threading.Thread(
            target=lambda: done.__setitem__(1, _run(env, timeout=2)))
        t1.start()
        self._await_poll(env)
        t2 = threading.Thread(
            target=lambda: done.__setitem__(2, _run(env)))
        t2.start()
        t1.join(15)
        t2.join(15)
        self.assertFalse(t1.is_alive() or t2.is_alive())
        self.assertEqual(done[1]["status"], "timeout", done[1])
        # The queued cell saw the dead registry entry, respawned, and ran on a
        # FRESH kernel — not the dead dir, not a stateless per-call run.
        self.assertEqual(done[2]["status"], "success", done[2])
        self.assertFalse(done[2]["kernel"]["reused"])
        self.assertEqual(sum(1 for c in env.commands if "nohup" in c), 2)
        reqs = [p for p in dispatched if "cell_req_" in p]
        self.assertEqual(len(reqs), 2)
        self.assertNotEqual(
            self._kernel_dir_of(reqs[0]), self._kernel_dir_of(reqs[1]),
            "queued cell must not ship a request to a discarded kernel")

    def test_queued_cell_on_remote_dead_kernel_respawns(self):
        """A kernel that dies remote-side while still registered (OOM,
        container restart, runner self-exit) passes the registry-membership
        check — the post-lock liveness re-probe must catch it, pop the corpse,
        and respawn rather than burn the full cell timeout on a dead dir."""
        import threading

        gate = threading.Event()
        dispatched, dirs = [], []
        dead = {"v": False}
        pids = iter(("4242", "5555"))

        def cat_handler(command):
            d = self._kernel_dir_of(command)
            if d and d not in dirs:
                dirs.append(d)
            if dirs and d == dirs[0]:
                gate.wait(10)
            return {"output": json.dumps(_cell()), "returncode": 0}

        def liveness(command):
            if "4242" in command and dead["v"]:
                return {"output": "", "returncode": 1}
            return {"output": "ALIVE\n", "returncode": 0}

        env = ScriptedEnv([
            ("nohup", lambda c: {"output": f"PID:{next(pids)}\n", "returncode": 0}),
            ("kill -0", liveness),
            ("cat ", cat_handler),
        ])

        self._spy_cell_ships(dispatched)

        done = {}
        t1 = threading.Thread(target=lambda: done.__setitem__(1, _run(env)))
        t1.start()
        self._await_poll(env)
        kernel1 = next(iter(_REMOTE_KERNELS.values()))
        t2 = threading.Thread(target=lambda: done.__setitem__(2, _run(env)))
        t2.start()
        # Wait until t2 is attached and queued on kernel.lock, then mark the
        # runner dead remote-side and let cell 1 finish.
        deadline = time.monotonic() + 10
        while kernel1.attached < 2:
            self.assertLess(time.monotonic(), deadline, "second cell never queued")
            time.sleep(0.005)
        dead["v"] = True
        gate.set()
        t1.join(15)
        t2.join(15)
        self.assertFalse(t1.is_alive() or t2.is_alive())
        self.assertEqual(done[1]["status"], "success", done[1])
        # The queued cell re-probed, found the corpse, popped it, and respawned.
        self.assertEqual(done[2]["status"], "success", done[2])
        self.assertFalse(done[2]["kernel"]["reused"])
        self.assertEqual(sum(1 for c in env.commands if "nohup" in c), 2)
        reqs = [p for p in dispatched if "cell_req_" in p]
        self.assertEqual(len(reqs), 2)
        self.assertNotEqual(
            self._kernel_dir_of(reqs[0]), self._kernel_dir_of(reqs[1]))
        # The dead kernel's dir was cleaned up by the last attached cell out.
        self.assertTrue(
            any("rm -rf" in c and dirs[0] in c for c in env.commands))

    def test_reset_during_running_cell_defers_teardown(self):
        """A concurrent reset must not kill a kernel under a running cell: the
        entry is popped (so the reset spawns fresh) but teardown defers to the
        last attached cell out — the local-kernel rule (hermes-agent#101861),
        missing remotely until now."""
        import threading

        gate = threading.Event()
        dirs = []

        def cat_handler(command):
            d = self._kernel_dir_of(command)
            if d and d not in dirs:
                dirs.append(d)
            if dirs and d == dirs[0] and "cell_res_" in command:
                gate.wait(10)
            return {"output": json.dumps(_cell()), "returncode": 0}

        env = ScriptedEnv([
            ("nohup", lambda c: {"output": "PID:4242\n", "returncode": 0}),
            ("kill -0", lambda c: {"output": "ALIVE\n", "returncode": 0}),
            ("cat ", cat_handler),
        ])

        done = {}
        t1 = threading.Thread(target=lambda: done.__setitem__(1, _run(env)))
        t1.start()
        self._await_poll(env)

        # reset=True pops the live kernel and runs on a fresh one, but must not
        # kill the old dir while cell 1 still polls it.
        result = _run(env, reset=True)
        self.assertEqual(result["status"], "success", result)
        self.assertTrue(result["kernel"].get("state_reset"))
        self.assertFalse(
            any("rm -rf" in c and dirs[0] in c for c in env.commands),
            "reset killed the kernel dir under a running cell")
        self.assertFalse(
            any("pkill -TERM -P" in c for c in env.commands),
            "reset killed the runner under a running cell")

        gate.set()
        t1.join(10)
        self.assertFalse(t1.is_alive())
        self.assertEqual(done[1]["status"], "success", done[1])
        # The last attached cell out owns the teardown: dir 1 is removed now.
        self.assertTrue(
            any("rm -rf" in c and dirs[0] in c for c in env.commands),
            "orphaned kernel was never torn down")

    def test_queue_wait_beyond_own_timeout_returns_timeout_and_keeps_kernel(self):
        """A queued cell waits on kernel.lock only up to its own cell budget; past
        that it gets an explicit timeout result and the busy kernel is kept (not
        killed, not discarded) so its state survives for the next call."""
        env = ScriptedEnv(_spawn_ok_handlers(
            [_cell(stdout="one\n"), _cell(stdout="two\n", execution_count=2)]))
        self.assertEqual(_run(env)["status"], "success")
        kernel = next(iter(_REMOTE_KERNELS.values()))
        kernel.lock.acquire()
        try:
            started = time.monotonic()
            result = _run(env, timeout=1)
            self.assertLess(time.monotonic() - started, 5)
        finally:
            kernel.lock.release()
        self.assertIsNotNone(result)
        self.assertEqual(result["status"], "timeout", result)
        self.assertTrue(result.get("queue_timeout"))
        self.assertNotIn("state_lost", result["kernel"])
        # The busy kernel was kept: still registered, never killed.
        self.assertTrue(any(k is kernel for k in _REMOTE_KERNELS.values()))
        self.assertFalse(any("pkill -TERM -P" in c or "rm -rf" in c for c in env.commands))
        # And the next call still runs on it, with its state intact.
        after = _run(env)
        self.assertEqual(after["status"], "success", after)
        self.assertTrue(after["kernel"]["reused"])
        self.assertEqual(sum(1 for c in env.commands if "nohup" in c), 1)

    def test_queue_timeout_through_execute_remote_keeps_kernel_state_e2e(self):
        """One layer above the fail-open test: hold A mid-poll, let B exhaust its
        budget via _execute_remote. B must get an explicit timeout (never a
        per-call launch alongside A), and A's state must still be available to C."""
        import threading
        from tools.code_execution_tool import _execute_remote

        gate = threading.Event()
        dispatched, results = [], {}

        def cat_handler(command):
            if "cell_res_" not in command:
                return {"output": "", "returncode": 0}
            if "cell_res_000001" in command:
                gate.wait(10)
                return {"output": json.dumps(_cell(stdout="a-state\n")), "returncode": 0}
            return {"output": json.dumps(_cell(stdout="c-sees-a\n", execution_count=2)),
                    "returncode": 0}

        env = ScriptedEnv([
            ("command -v python3", lambda c: {"output": "OK\n", "returncode": 0}),
            ("nohup", lambda c: {"output": "PID:4242\n", "returncode": 0}),
            ("kill -0", lambda c: {"output": "ALIVE\n", "returncode": 0}),
            ("cat ", cat_handler),
        ])
        self._spy_cell_ships(dispatched)
        cfg = {"timeout": 30, "max_tool_calls": 5}

        with patch("tools.code_execution_tool._load_config", side_effect=lambda: dict(cfg)), \
             patch("tools.code_execution_tool._get_or_create_env",
                   return_value=(env, "ssh")):
            t1 = threading.Thread(
                target=lambda: results.__setitem__(
                    "A", _execute_remote("a = 1", "t1", ["read_file"])))
            t1.start()
            # A is mid-poll and holds the kernel's cell lock.
            self._await_poll(env)

            # B has the same 1s budget as any caller, but A holds the kernel.
            cfg["timeout"] = 1
            b_result = json.loads(_execute_remote("b = 1", "t1", ["read_file"]))

            # No per-call fallback ran alongside A: no per-call sandbox, no script ship.
            self.assertFalse(
                any("hermes_exec_" in c or "script.py" in c for c in env.commands),
                "B fell open to the per-call path while A held the kernel")
            self.assertEqual(
                len([p for p in dispatched if "cell_req_" in p]), 1,
                "B shipped a cell request while A held the kernel")

            gate.set()
            t1.join(10)
            self.assertFalse(t1.is_alive())

            cfg["timeout"] = 30
            c_result = json.loads(_execute_remote("c = 1", "t1", ["read_file"]))

        self.assertEqual(b_result["status"], "timeout", b_result)
        self.assertIn("kept", b_result["error"])
        a_result = json.loads(results["A"])
        self.assertEqual(a_result["status"], "success", a_result)
        self.assertIn("a-state", a_result["output"])
        # C ran on A's kernel (same dir, reused, second execution) — A's state survived B.
        self.assertEqual(c_result["status"], "success", c_result)
        self.assertTrue(c_result["kernel"]["reused"])
        self.assertEqual(c_result["kernel"]["execution_count"], 2)
        reqs = [p for p in dispatched if "cell_req_" in p]
        self.assertEqual(len(reqs), 2)
        self.assertEqual(self._kernel_dir_of(reqs[0]), self._kernel_dir_of(reqs[1]))
        self.assertEqual(sum(1 for c in env.commands if "nohup" in c), 1)

    def test_queue_wait_spends_the_cell_budget(self):
        """The queue wait and the cell share one deadline: a cell that gets the
        kernel near its deadline is not handed a fresh full timeout."""
        env = ScriptedEnv(_spawn_ok_handlers([_cell()]))
        self.assertEqual(_run(env)["status"], "success")
        kernel = next(iter(_REMOTE_KERNELS.values()))
        # Deterministic clock: the lock wait consumes half the budget, then every
        # poll-sleep advances the clock. A bug that restarted the deadline after the
        # wait would spend the full budget again (8 sleeps instead of 4).
        clock = type("_Clock", (), {})()

        class _HalfBudgetLock:
            def __init__(self, clock):
                self._clock, self.waited, self.held = clock, None, False

            def acquire(self, timeout=None):
                self.waited = timeout
                self._clock.now += timeout / 2
                self.held = True
                return True

            def release(self):
                self.held = False

        clock.now = 100.0
        clock.sleeps = []

        def monotonic():
            return clock.now

        def sleep(seconds):
            clock.sleeps.append(seconds)
            clock.now += seconds

        kernel.lock = _HalfBudgetLock(clock)
        fake_time = type("_Time", (), {
            "monotonic": staticmethod(monotonic), "sleep": staticmethod(sleep),
        })()
        with patch("tools.code_kernel_remote.time", fake_time):
            result = _run(env, timeout=4)
        self.assertEqual(kernel.lock.waited, 4)
        self.assertEqual(result["status"], "timeout", result)
        # The cell got only the 2s left after queueing, not another full 4s.
        self.assertAlmostEqual(sum(clock.sleeps), 2.0)
        self.assertAlmostEqual(clock.now, 104.0)

    def test_parallel_execute_remote_calls_serialize_e2e(self):
        """End-to-end through _execute_remote: two concurrent calls resolve one
        kernel and must serialize on it, not interleave cell dispatch."""
        import threading
        from tools.code_execution_tool import _execute_remote

        gate = threading.Event()
        dispatched, results = [], []

        def cat_handler(command):
            if "cell_res_000001" in command:
                gate.wait(10)
            return {"output": json.dumps(_cell()), "returncode": 0}

        env = ScriptedEnv([
            ("command -v python3", lambda c: {"output": "OK\n", "returncode": 0}),
            ("nohup", lambda c: {"output": "PID:4242\n", "returncode": 0}),
            ("kill -0", lambda c: {"output": "ALIVE\n", "returncode": 0}),
            ("cat ", cat_handler),
        ])

        self._spy_cell_ships(dispatched)

        with patch("tools.code_execution_tool._load_config",
                   return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env",
                   return_value=(env, "ssh")):
            t1 = threading.Thread(
                target=lambda: results.append(_execute_remote("print(1)", "t1", ["read_file"])))
            t1.start()
            self._await_poll(env)
            second_waiting = threading.Event()
            self._signal_lock_waits(second_waiting)
            t2 = threading.Thread(
                target=lambda: results.append(_execute_remote("print(2)", "t1", ["read_file"])))
            t2.start()
            self.assertTrue(second_waiting.wait(10), "second execute_code never waited on the kernel lock")
            self.assertTrue(t2.is_alive(),
                            "second execute_code ran concurrently on one kernel")
            gate.set()
            t1.join(10)
            t2.join(10)
        self.assertFalse(t1.is_alive() or t2.is_alive())
        # Both calls ran ON THE KERNEL (kernel provenance in the result), not
        # silently on the stateless per-call path.
        self.assertEqual(len(results), 2)
        for r in results:
            parsed = json.loads(r)
            self.assertEqual(parsed["status"], "success", r)
            self.assertTrue(parsed.get("kernel"), r)
        reqs = [p for p in dispatched if "cell_req_" in p]
        self.assertEqual(len(reqs), 2)
        self.assertEqual(len(set(reqs)), 2)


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
        self.assertEqual(result["status"], "success", result)
        self.assertIn("per-call ran", result["output"])

    def test_execute_remote_falls_open_when_no_kernel_can_be_spawned(self):
        """The cold-spawn-unavailable control for the queue-timeout test: when no
        kernel can be spawned at all, _execute_remote still runs the code per-call."""
        from tools.code_execution_tool import _execute_remote

        env = ScriptedEnv([
            ("command -v python3", lambda c: {"output": "OK\n", "returncode": 0}),
            ("nohup", lambda c: {"output": "sh: cannot fork\n", "returncode": 1}),
            ("python3 script.py", lambda c: {"output": "per-call ran\n", "returncode": 0}),
        ])
        with patch("tools.code_execution_tool._load_config",
                   return_value={"timeout": 30, "max_tool_calls": 5}), \
             patch("tools.code_execution_tool._get_or_create_env",
                   return_value=(env, "ssh")), \
             patch("tools.code_execution_tool._remote_write"), \
             patch("tools.code_kernel_remote._remote_write"), \
             patch("tools.code_execution_tool._rpc_poll_loop"):
            result = json.loads(_execute_remote("print()", "t", ["read_file"]))
        self.assertEqual(result["status"], "success", result)
        self.assertIn("per-call ran", result["output"])
        self.assertNotIn("kernel", result)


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


if __name__ == "__main__":
    unittest.main()
