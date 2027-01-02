"""Session-persistent kernels for REMOTE terminal backends (docker/ssh/modal).

Remote backends offer one primitive — ``env.execute(cmd)``, run-to-completion
— so the three things the local kernel gets from owning a child are rebuilt:
a detached runner (``nohup ... &``, PID recorded, ``kill -0`` probed per cell);
a file-based CELL protocol in the kernel dir (``cell_req_NNNNNN.json`` /
``cell_res_NNNNNN.json``), sibling to the unchanged file-based TOOL-RPC protocol
(req_/res_) whose host-side ``_rpc_poll_loop`` starts per cell with the calling
thread's context (= per-cell tool authority); and death detection — a failed
liveness probe reads as *kernel died: state lost* and the next call respawns,
never a hung poll (every wait is bounded by the cell timeout).

Same invariants as local: owner = approval session key with the ``::child::``
qualifier (one resolver in tools.code_kernel), same generated tool stubs, same
output post-processing in the caller. ``reset=true`` kills and respawns. Spawn
failure fails OPEN to the per-call path with a note.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import logging
import secrets
import shlex
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from hermes_constants import hermes_home_key
from terminal_backends.backends import is_retired_env
from tools.clean_truncation import captured_stream
from tools.code_execution_rpc import RpcLog, _execute_checked, _private_dirs_cmd, _remote_write, in_flight_fields, tool_errors_since
from tools.code_kernel import (
    _LIVE_OUTPUT_CHARS, _LIVE_OUTPUT_NAME, RUNNER_CELL_SOURCE, KernelRegistry, live_output_payload, lost_state_note,
    stale_modules_warning)

logger = logging.getLogger(__name__)

# Host poll interval for a cell result file; each poll is one env.execute round-trip
# (0.1-0.4s on ssh/docker), so this is a floor, not a rate.
_CELL_POLL_INTERVAL = 0.5

# The remote runner: a forever-loop that polls for cell request files, execs them in one
# persistent namespace, writes response files. Pure files + stdlib only (transport-agnostic);
# cells and tool-RPC share the kernel dir under distinct prefixes.
REMOTE_KERNEL_RUNNER_SOURCE = '''\
"""Auto-generated Hermes REMOTE session-kernel runner (file cell protocol)."""
import contextlib
import io
import json
import os
import sys
import time
import traceback

KDIR = os.environ["HERMES_KERNEL_DIR"]
CELLS = os.path.join(KDIR, "cells")
_CAPTURE_LIMIT = {capture_limit}
_LIVE_PATH = os.path.join(CELLS, "{live_name}")
IDLE_EXIT_SECONDS = {idle_exit}

{cell_source}

def main():
    execution_count = 0
    last_activity = time.time()
    while True:
        pending = sorted(
            f for f in os.listdir(CELLS)
            if f.startswith("cell_req_") and f.endswith(".json")
        )
        if not pending:
            if time.time() - last_activity > IDLE_EXIT_SECONDS:
                return  # self-reap: nobody is talking to us anymore
            time.sleep(0.2)
            continue
        for name in pending:
            req_path = os.path.join(CELLS, name)
            try:
                with open(req_path, "r", encoding="utf-8") as f:
                    request = json.load(f)
            except Exception:
                # Partially-written request (ship in progress): retry next tick.
                continue
            os.remove(req_path)
            last_activity = time.time()
            execution_count += 1
            payload, _ = run_cell(request, execution_count)
            res_name = name.replace("cell_req_", "cell_res_")
            tmp = os.path.join(CELLS, res_name + ".tmp")
            # Cell results carry the executed code's output: owner-only, even if
            # the process umask is permissive.
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp, os.path.join(CELLS, res_name))
            if payload["status"] == "exit":
                return


if __name__ == "__main__":
    main()
'''


def _sh(env, cmd: str, timeout: int = 15) -> str:
    """Run *cmd* on the remote from ``/`` and return its output text."""
    result = env.execute(cmd, cwd="/", timeout=timeout)
    return (result.get("output", "") if isinstance(result, dict) else "") or ""


@dataclass
class RemoteKernel:
    """Host-side record of one detached remote kernel process."""

    env: Any
    env_type: str
    kernel_dir: str
    pid: str
    rpc_token: str
    owner: str
    last_used: float = field(default_factory=time.monotonic)
    execution_count: int = 0
    cell_seq: int = 0
    # Cells currently running on this kernel. Reap/evict skip attached
    # kernels: killing one mid-cell tears the runner out from under a live
    # poll loop (same guard as tools.code_kernel, hermes-agent#101861).
    attached: int = 0
    # Owned by a live delegate_task child: exempt from LRU eviction (the child's teardown disposes it).
    pinned: bool = False
    # Serializes cells, mirroring SessionKernel.lock: cell_seq minting, the
    # rpc-dir sweep, and the poll loop are all per-cell state. ``attached`` only
    # guards reap/evict; without it, parallel execute_code calls on one
    # kernel mint the same cell_req_NNNNNN.json and clobber each other.
    lock: threading.Lock = field(default_factory=threading.Lock)
    # The bound hosted scope at spawn (None outside a hosted scope): kernel maintenance (reap,
    # eviction kill, session-boundary shutdown) may run on another agent's thread or none at all,
    # and its commands reach the sandbox only under the scope that owns it.
    owner_scope: Any = None

    def sh(self, cmd: str, timeout: int = 15) -> str:
        with self._owning_scope():
            return _sh(self.env, cmd, timeout)

    @contextlib.contextmanager
    def _owning_scope(self):
        """Bind the captured owning scope for trusted teardown: the kernel record itself is the
        authority for whose sandbox its commands may reach, never a caller's bound scope. With the
        owning sandbox already bound (a later turn of it: its own, newer fence) or never hosted
        this is the identity."""
        from terminal_backends.hosted_scope import hosted_scope, sandbox_identity
        scope, bound = self.owner_scope, hosted_scope()
        if scope is None or (bound is not None and sandbox_identity(bound) == sandbox_identity(scope)):
            yield
            return
        from hermes_scope import push_state
        token = push_state(scope=scope, home=None, secrets=None, terminal=None)
        try:
            yield
        finally:
            token.reset()

    def is_alive(self) -> bool:
        """Bounded liveness probe: kill -0 through the transport. Any transport
        failure counts as dead — a dropped ssh connection and a dead runner are
        indistinguishable from here, and both have the same correct answer (respawn)."""
        try:
            return "ALIVE" in self.sh(f"kill -0 {shlex.quote(self.pid)} 2>/dev/null && echo ALIVE")
        except Exception:
            return False

    def stop_and_read_output(self) -> dict[str, Any]:
        """Kill a cell at its time limit, then return what it had printed, as its reply would have."""
        live = shlex.quote(f"{self.kernel_dir}/cells/{_LIVE_OUTPUT_NAME}")
        try:
            with self._owning_scope():
                done = self.env.execute(f"{self._kill_cmd()}; head -c {4 * (_LIVE_OUTPUT_CHARS + 8192)} {live} 2>/dev/null",
                                        cwd="/", timeout=20)
            return live_output_payload(done.get("output") or "") if done.get("returncode") == 0 else {}
        except Exception:
            # The timeout itself must still be reported when the sandbox cannot be read any more.
            logger.warning("remote kernel: could not read the timed-out cell's output", exc_info=True)
            return {}

    def _kill_cmd(self) -> str:
        # Kill the runner's children if the shell gave it a group, then the PID itself.
        q_pid = shlex.quote(self.pid)
        return f"pkill -TERM -P {q_pid} 2>/dev/null; kill {q_pid} 2>/dev/null"

    def kill(self) -> None:
        """Best-effort kill of the runner and its subprocesses, then rm -rf."""
        for cmd, failure in (
            (f"{self._kill_cmd()}; true", "remote kernel kill failed (transport?)"),
            (f"rm -rf {shlex.quote(self.kernel_dir)}", "remote kernel dir cleanup failed"),
        ):
            try:
                self.sh(cmd)
            except Exception:
                logger.debug(failure, exc_info=True)


def _kernel_key(owner: str, env_type: str, task_env_id: str, sandbox_tools: frozenset) -> tuple:
    """The hermes_tools stub module is generated from ``sandbox_tools`` once, at spawn, so a kernel
    is only reusable by calls with the SAME tool set; a different set gets its own kernel. So does
    another profile that holds the same session id, as for local kernels."""
    return (owner, hermes_home_key(), "remote", env_type, task_env_id, tuple(sorted(sandbox_tools)))


# Registry + lock shared-shape with code_kernel; teardown runs outside the lock.
_REGISTRY = KernelRegistry(lambda kernel: kernel.kill())
_REMOTE_KERNELS: dict[tuple, RemoteKernel] = _REGISTRY.kernels
# One short-lived acquisition lock per kernel key. Without it two concurrent
# first calls for the same key both see no entry, both spawn a runner, and the
# second registration overwrites the first, orphaning its runner. Weak values so
# finished keys leave nothing behind (a waiter holds a strong ref while queued).
_ACQUIRE_LOCKS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def _acquire_lock(key: tuple) -> threading.Lock:
    with _REGISTRY.lock:
        lock = _ACQUIRE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _ACQUIRE_LOCKS[key] = lock
        return lock


def shutdown_all_remote_kernels() -> None:
    _REGISTRY.shutdown()


def shutdown_remote_kernels_for_owner(owner: str) -> None:
    """Session-boundary disposal — wired to the same clear_session hook as
    local kernels, so /new and session close reap both kinds. The owner is
    resolved for the CURRENT scope, so a session close touches only the
    current agent's remote kernels, never another hosted agent's."""
    if owner:
        from tools.code_kernel import session_close_owner
        _REGISTRY.shutdown(session_close_owner(owner))


def shutdown_remote_kernels_where(owner_matches: Callable[[str], bool]) -> None:
    """Dispose every remote kernel whose owner satisfies the predicate (a finished child's kernels)."""
    _REGISTRY.shutdown(owner_matches=owner_matches)


def stop_idle_kernels_in(env: Any) -> None:
    """Drop the kernels that live in *env*, a retired one; their owners' next call reports the loss. One that runs
    a cell is stopped when that ends (``execute_in_remote_kernel``)."""
    with _REGISTRY.lock:
        dropped = [_REGISTRY.pop_lost(key, "gone") for key, kernel in list(_REMOTE_KERNELS.items()) if kernel.env is env]
        doomed = [kernel for kernel in dropped if not kernel.attached]
    for kernel in doomed:
        kernel.kill()


def _reap_unlocked(idle_timeout: int) -> list[RemoteKernel]:
    """Pop idle-expired, unattached remote kernels; caller tears them down outside the lock. The
    runner self-exits after the same idle window, so this clears the HOST-side entry — without it
    the map grew one entry per never-revisited (owner, env_type, task_env_id) for the gateway's life."""
    now = time.monotonic()
    doomed = [key for key, kernel in _REMOTE_KERNELS.items()
              if kernel.attached == 0 and now - kernel.last_used > idle_timeout]
    return [_REGISTRY.pop_lost(key, "idle") for key in doomed]


def _evict_over_cap_unlocked(keep: tuple) -> list[RemoteKernel]:
    """Pop least-recently-used unattached remote kernels beyond the process-wide cap (the same
    ``max_session_kernels`` bound as local kernels, applied independently to this map)."""
    from tools.code_kernel import _lifecycle_limits
    cap, _ = _lifecycle_limits()
    unpinned = [key for key in _REMOTE_KERNELS if not _REMOTE_KERNELS[key].pinned]
    if len(unpinned) <= cap:
        return []
    by_age = sorted((key for key in unpinned if key != keep and _REMOTE_KERNELS[key].attached == 0),
                    key=lambda key: _REMOTE_KERNELS[key].last_used)
    return [_REGISTRY.pop_lost(key, "evicted") for key in by_age[: len(unpinned) - cap]]


atexit.register(shutdown_all_remote_kernels)


def _spawn_remote_kernel(env, env_type: str, owner: str, task_env_id: str,
                         sandbox_tools: frozenset, *, idle_exit: int) -> Optional[RemoteKernel]:
    """Start a detached kernel runner on the remote. None on failure (dir removed)."""
    from tools.code_execution_tool import (
        MAX_STDOUT_BYTES, _env_temp_dir,
        _ship_env_file_and_launch, generate_hermes_tools_module,
    )
    kernel_dir = f"{_env_temp_dir(env)}/hermes_rkernel_{uuid.uuid4().hex[:12]}"
    q_dir = shlex.quote(kernel_dir)
    kernel = None
    try:
        # Private dirs: the kernel dir lives under a shared temp dir and carries
        # the RPC token (in req files), tool results, and cell code/output.
        # Fail closed on setup failure rather than ship secrets into a dir that
        # stayed permissive.
        _execute_checked(env, _private_dirs_cmd(kernel_dir, f"{kernel_dir}/cells",
                                                f"{kernel_dir}/rpc"),
                         "remote kernel dir setup", timeout=15)
        rpc_token = secrets.token_urlsafe(32)
        _remote_write(env, f"{kernel_dir}/kernel_runner.py", REMOTE_KERNEL_RUNNER_SOURCE.format(
            cell_source=RUNNER_CELL_SOURCE, live_name=_LIVE_OUTPUT_NAME, capture_limit=MAX_STDOUT_BYTES, idle_exit=idle_exit), check=True)
        _remote_write(env, f"{kernel_dir}/hermes_tools.py",
                      generate_hermes_tools_module(list(sandbox_tools), transport="file"), check=True)
        # kernel.env is removed after sourcing: the runner's env keeps the
        # values, so the token file need not sit at rest for the kernel's
        # lifetime. runner.log is pre-created 600 so the launch redirect never
        # lands at the remote's default umask. The inner `&` stays inside the
        # subshell where `$!` resolves to the runner pid.
        launch_cmd = _ship_env_file_and_launch(
            env, kernel_dir, "kernel.env",
            "rm -f ./kernel.env && touch runner.log && chmod 600 runner.log && "
            '{ nohup python3 kernel_runner.py > runner.log 2>&1 & echo "PID:$!"; }',
            rpc_dir=f"{kernel_dir}/rpc", rpc_token=rpc_token,
            HERMES_KERNEL_DIR=kernel_dir, PYTHONPATH=kernel_dir)
        started = _sh(env, launch_cmd, timeout=20)
        pid = next((line.strip()[4:].strip() for line in started.splitlines()
                    if line.strip().startswith("PID:")), "")
        if not pid.isdigit():
            logger.warning("remote kernel spawn returned no PID: %r", started)
        else:
            candidate = RemoteKernel(env=env, env_type=env_type, kernel_dir=kernel_dir,
                                     pid=pid, rpc_token=rpc_token, owner=owner)
            if candidate.is_alive():
                kernel = candidate
            else:
                # Died instantly (missing python3 was pre-checked by the caller,
                # so this is unexpected) — surface the runner log.
                try:
                    logger.warning("remote kernel died at spawn: %s",
                                   _sh(env, f"cat {q_dir}/runner.log", timeout=10)[:500])
                except Exception:
                    pass
    except Exception:
        logger.warning("remote kernel spawn failed", exc_info=True)
    if kernel is None:
        try:
            _sh(env, f"rm -rf {q_dir}")
        except Exception:
            pass
    return kernel


def _acquire_remote_kernel(env, env_type: str, owner: str, task_env_id: str,
                           sandbox_tools: frozenset, *, reset: bool,
                           idle_exit: int) -> tuple[Optional[RemoteKernel], bool, bool, str]:
    """Find/respawn the owner's kernel: (kernel|None, reused, state_reset, lost_why); reaps
    idle-expired entries on the way in. ``lost_why`` is ``""`` unless earlier state is gone
    without a reset (the registry evicted or reaped it, or the remote process is gone)."""
    from terminal_backends.hosted_scope import hosted_scope
    owner_scope = hosted_scope()
    key = _kernel_key(owner, env_type, task_env_id, sandbox_tools)
    state_reset = False
    with _acquire_lock(key):
        with _REGISTRY.lock:
            expired = _reap_unlocked(idle_exit)
            kernel = _REMOTE_KERNELS.get(key)
            lost_why = _REGISTRY.take_lost(key)
            if kernel is not None:
                # Attach under the same lock as the fetch so no drop below can
                # slip between lookup and attach; the caller owns the decrement.
                kernel.attached += 1
        if reset:
            lost_why = ""
        for doomed in expired:
            doomed.kill()

        def _drop(doomed: RemoteKernel) -> None:
            """Unregister and detach. Kill immediately only when no cell is running
            or queued on it — otherwise the last attached cell's ``finally`` owns the
            teardown (code_kernel.py:678-681 parity). Without the deferral a
            concurrent reset or a transiently-failed is_alive probe rm -rf's the
            kernel dir out from under a serialized mid-poll cell."""
            with _REGISTRY.lock:
                if _REMOTE_KERNELS.get(key) is doomed:
                    _REMOTE_KERNELS.pop(key)
                doomed.attached -= 1
                orphan = doomed.attached == 0
            if orphan:
                doomed.kill()

        if kernel is not None and reset:
            _drop(kernel)
            kernel, state_reset = None, True
        if kernel is not None and is_retired_env(kernel.env):
            stop_idle_kernels_in(kernel.env)
            _drop(kernel)
            kernel, lost_why = None, "gone"
        if kernel is not None and not kernel.is_alive():
            # Transport drop, container restart, self-reaped on idle, OOM — all
            # the same answer: report the loss, respawn fresh (kill is then only
            # best-effort dir cleanup; the process is already gone).
            _drop(kernel)
            kernel, lost_why = None, "gone"
        reused = kernel is not None
        if reused:
            # A marker only describes the kernel a NEW one replaces; one left by a race with this
            # live kernel already registered reports nothing.
            lost_why = ""
        else:
            kernel = _spawn_remote_kernel(env, env_type, owner, task_env_id, sandbox_tools, idle_exit=idle_exit)
            if kernel is not None:
                from agent.delegation_context import is_delegated_child_context
                kernel.pinned = is_delegated_child_context()
                kernel.owner_scope = owner_scope
            with _REGISTRY.lock:
                if kernel is not None:
                    _REMOTE_KERNELS[key] = kernel
                    kernel.attached += 1
                elif lost_why:
                    # Fail-open runs per-call, whose result has no kernel report: keep it for the next call.
                    _REGISTRY.mark_lost(key, lost_why)
    return kernel, reused, state_reset, lost_why


def _run_remote_cell(kernel: RemoteKernel, code: str, deadline: float) -> tuple[str, dict[str, Any]]:
    """Ship one cell request and poll for its result until *deadline* (time.monotonic):
    (cell status, payload)."""
    kernel.cell_seq += 1
    seq = f"{kernel.cell_seq:06d}"
    q_cells, q_res = shlex.quote(f"{kernel.kernel_dir}/cells"), shlex.quote(f"cell_res_{seq}.json")
    # One round-trip: tmp write + rename publishes the request atomically.
    _remote_write(kernel.env, f"{kernel.kernel_dir}/cells/cell_req_{seq}.json",
                  json.dumps({"id": seq, "code": code}, ensure_ascii=False), atomic=True, check=True)
    while time.monotonic() < deadline:
        try:
            body = kernel.sh(f"cat {q_cells}/{q_res} 2>/dev/null", timeout=20).strip()
        except Exception:
            # One flaky round-trip is not kernel death; liveness decides.
            body = ""
        if body:
            try:
                payload = json.loads(body)
                status = payload.get("status", "error")
            except ValueError:
                payload, status = {}, "protocol-error"
            try:
                kernel.sh(f"rm -f {q_cells}/{q_res}", timeout=10)
            except Exception:
                # Best-effort: the cell already ran, so raising here would send
                # the caller to its per-call fallback and run the code twice.
                # A leftover result file is harmless (seq is monotonic).
                logger.debug("remote kernel: cell result cleanup failed", exc_info=True)
            return status, payload
        time.sleep(_CELL_POLL_INTERVAL)
    return "timeout", {}


def _kernel_info(reused: bool, state_reset: bool, lost_why: str) -> dict[str, Any]:
    """The ``kernel`` sub-dict every remote-kernel result carries."""
    info: dict[str, Any] = {"reused": reused, "remote": True}
    if state_reset:
        info["state_reset"] = True
    if lost_why:
        info.update(state_lost=True, note=(
            "The previous remote kernel was gone (transport drop, container "
            "restart, or idle self-exit); state from earlier calls was lost and a fresh kernel was started."
            if lost_why == "gone" else lost_state_note(lost_why)))
    return info


def _queue_timeout_result(*, reused: bool, state_reset: bool, lost_why: str) -> dict[str, Any]:
    """Result for a cell that never got its turn within its own timeout because another cell
    still holds the kernel: a busy kernel is not an unavailable one. Unlike a cell timeout the
    kernel is kept — not killed, not discarded — so the running cell's state survives; the queued
    code did not run."""
    return {
        "status": "timeout", "stdout": "", "stderr": "", "traceback": "",
        "tool_calls_made": 0, "kernel": _kernel_info(reused, state_reset, lost_why),
        "tool_errors": [],
        "queue_timeout": True,
    }


def execute_in_remote_kernel(
    code: str, *, env, env_type: str, task_env_id: str, sandbox_tools: frozenset,
    timeout: int, max_tool_calls: int, reset: bool, idle_exit: int = 1800,
    session_id: str | None = None, turn_id: str | None = None, conversation_id: str | None = None,
) -> Optional[dict[str, Any]]:
    """Run one cell in the owner's remote kernel. Returns the raw cell result dict (caller
    post-processes output), or ``None`` only when no kernel could be spawned (the caller falls
    open to per-call). A cell that cannot get its turn within its own timeout because another cell
    is still running on the kernel gets an explicit timeout result instead: the busy kernel is
    kept, not killed, so its state stays available to later calls.
    ``state_lost``/``state_reset``/``reused`` ride in the ``kernel`` sub-dict."""
    from tools.code_kernel import _resolve_owner
    owner = _resolve_owner(task_env_id)
    key = _kernel_key(owner, env_type, task_env_id, sandbox_tools)
    # One deadline for the whole call: queueing for a busy kernel spends the cell's own budget,
    # so neither re-acquisition nor the lock wait hands out a fresh full timeout.
    deadline = time.monotonic() + timeout
    for _attempt in range(2):
        kernel, reused, state_reset, lost_why = _acquire_remote_kernel(
            env, env_type, owner, task_env_id, sandbox_tools, reset=reset, idle_exit=idle_exit)
        if kernel is None:
            return None  # fail open to per-call: no kernel could be spawned
        kernel.last_used = time.monotonic()
        with _REGISTRY.lock:
            evicted = _evict_over_cap_unlocked(keep=key)
        for doomed in evicted:
            doomed.kill()
        try:
            # One cell at a time per kernel (SessionKernel.lock parity): concurrent
            # cells race cell_seq minting and let one cell's rpc-dir sweep delete a
            # sibling's in-flight tool-RPC requests. The wait is bounded by what is
            # left of this call's own cell budget.
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not kernel.lock.acquire(timeout=remaining):
                # Busy kernel, not an unavailable one: report an explicit timeout
                # and keep the kernel so the running cell's state survives. Failing
                # open to per-call here would run this code alongside the busy cell,
                # without the session variables it was queued to use.
                return _queue_timeout_result(reused=reused, state_reset=state_reset, lost_why=lost_why)
            try:
                with _REGISTRY.lock:
                    registered = _REMOTE_KERNELS.get(key) is kernel
                if not registered:
                    # Popped while queued on the lock (a sibling cell timed out
                    # or exited, a reset/shutdown dropped it): re-acquire once —
                    # the retry respawns a fresh kernel instead of degrading
                    # this call to stateless per-call.
                    continue
                if not kernel.is_alive():
                    # Registered but dead remote-side (OOM, container restart,
                    # runner self-exit): pop so the retry respawns, rather than
                    # burning the cell timeout polling a dead kernel dir.
                    with _REGISTRY.lock:
                        if _REMOTE_KERNELS.get(key) is kernel:
                            _REGISTRY.pop_lost(key, "gone")
                    continue
                if deadline - time.monotonic() <= 0:
                    # The lock came free at the deadline: do not ship a cell the
                    # remaining budget cannot cover (that would time out and kill
                    # the kernel the busy cell just finished on).
                    return _queue_timeout_result(reused=reused, state_reset=state_reset, lost_why=lost_why)
                return _run_attached_cell(kernel, key, code, env=env, task_env_id=task_env_id,
                                          sandbox_tools=sandbox_tools, deadline=deadline,
                                          max_tool_calls=max_tool_calls,
                                          reused=reused, state_reset=state_reset, lost_why=lost_why,
                                          session_id=session_id, turn_id=turn_id,
                                          conversation_id=conversation_id)
            finally:
                kernel.lock.release()
        finally:
            with _REGISTRY.lock:
                kernel.attached -= 1
                kernel.last_used = time.monotonic()
                # Popped while cells were still attached (reset, dead-probe,
                # shutdown): the last one out owns the teardown, mirroring
                # code_kernel.py's orphaned-kernel rule.
                orphaned = kernel.attached == 0 and _REMOTE_KERNELS.get(key) is not kernel
            if orphaned:
                kernel.kill()
            elif not kernel.attached and is_retired_env(kernel.env):
                _REGISTRY.discard(key, kernel, lost="gone")
    return None  # re-acquire raced another teardown; fail open to per-call


def _run_attached_cell(kernel: RemoteKernel, key: tuple, code: str, *, env, task_env_id: str,
                       sandbox_tools: frozenset, deadline: float, max_tool_calls: int,
                       reused: bool, state_reset: bool, lost_why: str,
                       session_id: str | None = None, turn_id: str | None = None,
                       conversation_id: str | None = None) -> dict[str, Any]:
    from tools.code_execution_tool import _rpc_poll_loop
    from tools.context import propagate_context_to_thread
    # Clean stale tool-RPC requests from a previous cell before arming this cell's poll loop, so
    # a background thread the last cell leaked cannot smuggle a call into this authority window.
    q_rpc = shlex.quote(kernel.kernel_dir + '/rpc')
    try:
        kernel.sh(f"rm -f {q_rpc}/req_* {q_rpc}/res_*", timeout=10)
    except Exception:
        pass
    tool_call_counter, tool_call_log, stop_event = [0], RpcLog(), threading.Event()
    # Per-cell RPC thread carrying THIS call's approval/session context — the remote analogue
    # of CellAuthority: authority lives exactly as long as the cell's poll loop.
    rpc_thread = threading.Thread(
        target=propagate_context_to_thread(_rpc_poll_loop), daemon=True,
        args=(env, f"{kernel.kernel_dir}/rpc", task_env_id, tool_call_log, tool_call_counter,
              max_tool_calls, sandbox_tools, stop_event, kernel.rpc_token, session_id, turn_id,
              conversation_id))
    rpc_thread.start()
    cell_status, cell_payload = "no-result", {}
    try:
        cell_status, cell_payload = _run_remote_cell(kernel, code, deadline)
    except Exception:
        # The atomic ship is the only remote call here that can raise (the poll
        # and result cleanup are best-effort), so the request never reached the runner and the
        # caller's per-call fallback runs the code exactly once. Kill the
        # kernel as the timeout path does: leaving it registered would let the
        # next call reuse a kernel whose state silently missed this cell.
        _REGISTRY.discard(key, kernel, lost=(lost_why or "failed") if (lost_why or reused) else "")
        raise
    finally:
        in_flight = in_flight_fields(tool_call_log)
        stop_event.set()
        if cell_status == "timeout":  # first: nothing may run past the limit while its output is read
            cell_payload = kernel.stop_and_read_output()
        rpc_thread.join(timeout=5)
    kernel_info = _kernel_info(reused, state_reset, lost_why)
    result: dict[str, Any] = {
        "status": "error", "stdout": captured_stream(cell_payload, "stdout"), "stderr": captured_stream(cell_payload, "stderr"),
        "traceback": cell_payload.get("traceback", ""), "tool_calls_made": tool_call_counter[0], "kernel": kernel_info,
        "tool_errors": tool_errors_since(tool_call_log), "stdout_clipped": bool(cell_payload.get("stdout_clipped")),
    }
    if cell_status not in ("ok", "exit"):
        result["in_flight"] = in_flight or in_flight_fields(tool_call_log)
    if cell_status in ("timeout", "protocol-error", "no-result"):
        # No safe way to interrupt one cell in place (same contract as local): kill, report, respawn.
        _REGISTRY.discard(key, kernel)
        if cell_status == "timeout":
            result["status"] = "timeout"
        kernel_info.update(ended=True, state_lost=True, note=(
            "Cell timed out; the remote session kernel was killed and its state was lost. The next call "
            "starts a fresh kernel." if cell_status == "timeout"
            else "Remote kernel protocol failure; kernel killed, state lost."))
        return result
    if cell_status == "exit":
        _REGISTRY.discard(key, kernel)
        kernel_info["ended"] = True
    kernel.execution_count = kernel_info["execution_count"] = int(cell_payload.get("execution_count", 0) or 0)
    if cell_status in ("ok", "exit"):
        result["status"] = "success"
    result["stderr_clipped"] = bool(cell_payload.get("stderr_clipped"))
    if cell_status == "error" and result["traceback"]:
        result["error"] = result["traceback"].strip().splitlines()[-1]
    stale_warning = stale_modules_warning(cell_payload)
    if stale_warning:
        kernel_info["warning"] = stale_warning  # the caller rebuilds the result but keeps `kernel`
    return result
