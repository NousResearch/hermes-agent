"""Session-persistent Python kernels for execute_code: one child per (owner, profile home, mode,
interpreter, tool-set), one code cell per call, state survives across cwd changes.

Constraints, in order: (1) SAME security envelope as per-call (``_build_child_env``
scrubbing, ``_rpc_server_loop`` token + per-cell tool budget, ANSI strip + secret
redaction) — only lifetime widens. (2) A wedged kernel dies, never hangs the agent:
timeout/interrupt kills the process tree and drops the registry entry; state loss is
deliberate (a cell cannot be interrupted in place safely). (3) Env frozen at spawn:
later passthrough is invisible until ``reset=true`` (the result names the kernel).

Wire protocol: one JSON request per stdin line ``{"id", "code"}``; replies framed on
stdout as ``<SENTINEL> <byte-length>\\n<json>`` with a per-kernel random SENTINEL from
the env. Bytes outside frames are raw fd output attributed to the running cell (calls
are serialized per kernel). A forged frame can only fake its own cell result.
Also hosts what ``tools.code_kernel_remote`` shares: owner resolution, registry, cell core.
"""

from __future__ import annotations

import atexit
import glob
import json
import logging
import os
import queue
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict

from agent import deadline as agent_deadline
from agent.delegation_context import current_delegation_id, is_delegated_child_context
from agent.redaction.cut import CONTEXT_CHARS, seal
from hermes_cli._subprocess_compat import agent_job_prefix
from hermes_constants import hermes_home_key
from tools.code_execution_rpc import RpcLog, dispatch_sandbox_call, in_flight_fields, tool_errors_since
from tools.context import propagate_context_to_thread, script_stop_scope
from tools.results import truncation_notice
from tools.code_output_advice import saved_output_advice
from tools.clean_truncation import capped_spill, captured_stream
from tools.terminal_tool_result import _cwd_fallback_note

logger = logging.getLogger(__name__)


class _IdentityKwargs(TypedDict, total=False):
    session_id: str
    turn_id: str
    conversation_id: str

_IS_WINDOWS = sys.platform == "win32"

# Runner-side cap on captured python-level output; the host re-applies its own MAX_STDOUT cap.
_RUNNER_CAPTURE_BYTES = 1_000_000

# Runner-side cap on a cell's full-stdout spill, in characters (the runner slices str).
_RUNNER_SPILL_CHARS = 5_000_000

# Where a running cell's printed text is mirrored, in the kernel's own directory. At most this many
# characters are shown from it; the runner keeps 8192 more, to spot a secret the cut goes through.
_LIVE_OUTPUT_NAME = "cell_live_output.txt"
_LIVE_OUTPUT_CHARS = 1_000_000

# Read bound for a cell spill file, in bytes: the runner writes at most _RUNNER_SPILL_CHARS
# characters as UTF-8 (<= 4 bytes each) plus a short marker, so anything larger at that
# name is a swapped-in file, not our spill. A char-count bound here would refuse genuine
# multibyte (CJK, accented) spills and drop them to the clipped-head fallback.
_CELL_SPILL_READ_CAP = 4 * _RUNNER_SPILL_CHARS + 4096

# The reply and raw stderr arrive through two pipes. How long a settled cell waits for the rest of its
# stderr: only a kernel that lost its stderr pipe, or died with a child still holding it, takes this long.
_STDERR_END_WAIT_S = 2.0

# Shared by both generated runners (which define _CAPTURE_LIMIT and _LIVE_PATH first): exec one request in the
# persistent GLOBALS namespace, build the payload. `__name__` is `__main__` as on the per-call path.
RUNNER_CELL_SOURCE = '''\
import linecache

GLOBALS = {"__name__": "__main__", "__builtins__": __builtins__}
# Only terminal-initiated cwd changes override Python's own os.chdir between cells.
_LAST_TERMINAL_CWD = None
# Relative PYTHONPATH components (an empty one means the cwd) were made absolute against the
# launch directory at startup; a terminal cd re-roots them so imports resolve where a fresh
# kernel in that directory would.
def _rooted(root, component):
    return os.path.normpath(os.path.join(root, component))


def _capture_pythonpath_block():
    """Keep one record per configured component, even when startup deduplicated its path."""
    components = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if all(os.path.isabs(part) for part in components):
        return []
    try:
        launch = os.getcwd()
    except OSError:
        return []
    # Skip the runner. Startup hooks may insert paths anywhere before we run.
    owners = {entry: entry for entry in reversed(sys.path[1:]) if isinstance(entry, str)}
    block = []
    for part in components:
        path = _rooted(launch, part)
        if path in owners:
            block.append((part, owners[path]))
    return block


_PYTHONPATH_BLOCK = _capture_pythonpath_block()


def _move_to_terminal_cwd(new_cwd):
    global _PYTHONPATH_BLOCK
    os.chdir(new_cwd)
    if not _PYTHONPATH_BLOCK:
        return
    root = os.getcwd()
    # Identify startup strings by identity so a cell's equal-valued additions stay put.
    slots = {id(entry): i for i, entry in reversed(list(enumerate(sys.path))) if i}
    moved, owners, replacements = [], {}, {}
    position = 0
    for part, entry in _PYTHONPATH_BLOCK:
        slot = slots.get(id(entry))
        if slot is None:  # a cell removed this entry
            continue
        replacements.setdefault(slot, [])
        # A duplicate that becomes distinct belongs after all preceding components,
        # not necessarily beside the entry it shared in the previous directory.
        position = max(position, slot)
        path = _rooted(root, part)
        if path not in owners:
            owners[path] = path
            replacements[position].append(path)
        moved.append((part, owners[path]))
    sys.path[:] = [path for i, entry in enumerate(sys.path) for path in replacements.get(i, (entry,))]
    _PYTHONPATH_BLOCK = moved


# Up to the last cut (only the local runner saves a file), and the 8192 characters behind it that the
# host needs to spot a secret the cut went through.
_KEEP_LIMIT = max(_CAPTURE_LIMIT, globals().get("_SPILL_CAP", 0)) + 8192


class _CappedText(io.StringIO):
    """Captured cell text that stops growing at _KEEP_LIMIT and counts what it drops: a print loop
    must not fill the memory with text nobody reads."""
    dropped = 0

    def write(self, text):
        room = max(_KEEP_LIMIT - self.tell(), 0)
        super().write(text if len(text) <= room else text[:room])
        self.dropped += max(len(text) - room, 0)
        return len(text)


class _Mirror:
    """The start of what a cell prints, stdout and stderr together, on disk as it is printed: a cell
    killed at its time limit never replies, so the host reads it from there."""
    def __init__(self):
        self._file, self._room = None, 1_000_000 + 8192
        try:
            self._file = os.fdopen(os.open(_LIVE_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb", buffering=0)
        except OSError:
            self._room = 0

    def add(self, text):
        if self._room > 0:
            try:
                self._file.write(text[:self._room].encode("utf-8", "replace"))
                self._room -= len(text)
            except Exception:  # closed, or disk full: the capture still holds the text
                self._room = 0

    def drop(self):
        try:
            self._file.close()
            os.unlink(_LIVE_PATH)
        except Exception:
            pass


class _LiveText(_CappedText):
    def __init__(self, mirror):
        super().__init__()
        self._mirror = mirror

    def write(self, text):
        written = super().write(text)
        self._mirror.add(text)
        return written


def _clip(text):
    """Keep at most _CAPTURE_LIMIT UTF-8 bytes (not characters): the reply frame is bounded in
    bytes, so a multibyte cell must not produce a frame many times the cap."""
    data = text.encode("utf-8", "ignore")
    if len(data) <= _CAPTURE_LIMIT:
        return text, False
    return data[:_CAPTURE_LIMIT].decode("utf-8", "ignore"), True


def _after_clip(text):
    data = text.encode("utf-8", "ignore")
    if len(data) <= _CAPTURE_LIMIT:
        return ""
    return data[_CAPTURE_LIMIT:_CAPTURE_LIMIT + 8192 * 4].decode("utf-8", "ignore")[:8192]


_MODULE_RECORDS = {}
_STDLIB_PREFIX = os.path.dirname(os.__file__) + os.sep
_INSTALLED_MARKERS = (os.sep + "site-packages" + os.sep, os.sep + "dist-packages" + os.sep)


def _edited_modules(report):
    """Record the source mtime and import spec of every imported project module; with
    *report*, name those whose file changed while the same import stayed loaded (a reload or
    re-import installs a new spec, so it is not named). Each change is named once."""
    edited = []
    for name, module in list(sys.modules.items()):
        try:
            # Read the module dict directly: attribute access would trigger lazy loaders.
            fields = object.__getattribute__(module, "__dict__")
            path, spec = fields.get("__file__"), fields.get("__spec__")
            if (not isinstance(name, str) or not isinstance(path, str) or not path.endswith(".py")
                    or path.startswith(_STDLIB_PREFIX) or any(marker in path for marker in _INSTALLED_MARKERS)):
                continue
            mtime = os.stat(path).st_mtime_ns
        except Exception:  # anything may sit in sys.modules
            continue
        seen = _MODULE_RECORDS.get(name)
        if report and seen is not None and seen[0] != mtime and seen[1] is spec:
            edited.append(name)
        if report or seen is None or seen[1] is not spec:
            _MODULE_RECORDS[name] = (mtime, spec)
    return sorted(edited)


def _scan_edited_modules(report):
    """The scan reads state a cell may have left in any shape; it must never fail a cell."""
    try:
        return _edited_modules(report)
    except Exception:
        return []


def _starting_directory():
    """Where this cell's relative paths resolve: an earlier cell may have moved or removed it."""
    try:
        return os.getcwd()
    except OSError:
        return ""


def run_cell(request, execution_count):
    """Exec one cell; returns (response payload, stdout text up to _KEEP_LIMIT)."""
    global _LAST_TERMINAL_CWD
    mirror = _Mirror()
    out, err = _LiveText(mirror), _LiveText(mirror)
    status, trace = "ok", ""
    # An imported module keeps the code it was loaded with: name the ones edited on disk since
    # the last cell, so a fix that "still fails" is not mistaken for a wrong fix.
    stale_modules = _scan_edited_modules(True)
    started_in = ""
    # A per-cell name registered in linecache lets inspect.getsource() and tracebacks read a
    # cell's code back in later cells; one shared "<cell>" name had no source to show.
    code, filename = request["code"], "<cell-%d>" % execution_count
    linecache.cache[filename] = (len(code), None, io.StringIO(code, newline=None).readlines(), filename)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            # The session's terminal cwd moves the cell, not the kernel. Only a CHANGED terminal
            # cwd overrides a cell's own os.chdir, so Python-side chdir still persists otherwise.
            terminal_cwd = request.get("cwd")
            if terminal_cwd and terminal_cwd != _LAST_TERMINAL_CWD:
                _move_to_terminal_cwd(terminal_cwd)
                _LAST_TERMINAL_CWD = terminal_cwd
            started_in = _starting_directory()
            exec(compile(code, filename, "exec"), GLOBALS)
    except SystemExit as exc:
        status, trace = "exit", "SystemExit: " + repr(exc.code)
    except BaseException as exc:
        # Drop this runner frame: the model should see its own code, not the kernel's exec call.
        status, trace = "error", "".join(traceback.format_exception(type(exc), exc, exc.__traceback__.tb_next))
    mirror.drop()
    _scan_edited_modules(False)  # modules this cell imported are watched from now on
    stdout_text, stdout_clipped = _clip(out.getvalue())
    stderr_text, stderr_clipped = _clip(err.getvalue())
    if stderr_clipped:
        stderr_text += "\\n\\n... [OUTPUT TRUNCATED - %d chars of stderr omitted] ...\\n" % (len(err.getvalue()) + err.dropped - len(stderr_text))
    # The reply must stay under the host's frame bound: exception text is unbounded otherwise
    # and a legit reply would parse as a forged frame.
    trace, _ = _clip(trace)
    return {
        "stale_modules": stale_modules,
        "id": request.get("id", ""), "status": status,
        "stdout": stdout_text, "stderr": stderr_text,
        "stdout_clipped": stdout_clipped, "stderr_clipped": stderr_clipped,
        "stdout_after": _after_clip(out.getvalue()), "stderr_after": _after_clip(err.getvalue()),
        "traceback": trace, "execution_count": execution_count, "cwd": started_in,
    }, out.getvalue()
'''

KERNEL_RUNNER_SOURCE = f'''\
"""Auto-generated Hermes session-kernel runner. One exec cell per request."""
import contextlib
import io
import json
import os
import sys
import threading
import traceback

_SENTINEL = os.environ["HERMES_KERNEL_SENTINEL"]
_CAPTURE_LIMIT = {_RUNNER_CAPTURE_BYTES}
_SPILL_DIR = os.environ.get("HERMES_KERNEL_SPILL_DIR", "")
_SPILL_CAP = {_RUNNER_SPILL_CHARS}
_LIVE_PATH = os.path.join(_SPILL_DIR, "{_LIVE_OUTPUT_NAME}")
_PARENT_PROCESS_HANDLE = os.environ.pop("HERMES_KERNEL_PARENT_PROCESS_HANDLE", "")


def _start_parent_process_watchdog():
    """Exit when the exact Windows parent process object is signaled.

    The inherited SYNCHRONIZE handle names a process object, not a reusable
    PID. Missing or invalid handles fail open so watchdog setup can never kill
    an otherwise healthy kernel.
    """
    global _PARENT_PROCESS_HANDLE
    raw_handle = _PARENT_PROCESS_HANDLE
    _PARENT_PROCESS_HANDLE = ""
    if sys.platform != "win32" or not raw_handle:
        return
    try:
        import ctypes
        from ctypes import wintypes

        handle = int(raw_handle)
        if handle <= 0:
            return
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.SetHandleInformation.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.DWORD,
        ]
        kernel32.SetHandleInformation.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        # This process needs the handle, but user code spawned by a cell must
        # not pass it any further. If Windows refuses to clear inheritance,
        # disable the watchdog rather than leak the handle into cell children.
        if not kernel32.SetHandleInformation(handle, 0x00000001, 0):
            kernel32.CloseHandle(handle)
            return
    except (ImportError, OSError, TypeError, ValueError):
        return

    def _wait():
        try:
            result = kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
        finally:
            kernel32.CloseHandle(handle)
        if result == 0x00000000:  # WAIT_OBJECT_0: the parent exited
            os._exit(0)

    threading.Thread(target=_wait, name="hermes-parent-watchdog", daemon=True).start()


_start_parent_process_watchdog()


def _detach_request_channel():
    """Move the host's request pipe off fd 0 and leave /dev/null there. Cells and the
    subprocesses they spawn inherit fd 0: on the request pipe, input() or a stdin-reading
    child blocked until the cell timeout, and a background reader swallowed the next cell."""
    requests = os.fdopen(os.dup(0), "r", encoding="utf-8")
    null_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null_fd, 0)
    os.close(null_fd)
    return requests


_requests = _detach_request_channel()
_real_stdout = sys.stdout
_raw_stderr = os.dup(2)  # a cell may point fd 2 elsewhere

{RUNNER_CELL_SOURCE}

def _spill(text, spill_name):
    """Best-effort: write the FULL clipped stdout to disk, return its path or ""."""
    if not _SPILL_DIR:
        return ""
    try:
        spill_path = os.path.join(_SPILL_DIR, spill_name)
        # Exclusive create: cell code shares this dir and could squat the spill name
        # with a symlink; refuse to follow it onto a host file rather than overwrite.
        fd = os.open(spill_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                     | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            f = os.fdopen(fd, "w", encoding="utf-8", errors="replace")
        except Exception:
            os.close(fd)
            raise
        with f:
            f.write(text[:_SPILL_CAP])
            if len(text) > _SPILL_CAP:
                f.write("\\n\\n[... spill capped ...]")
        return spill_path
    except Exception:
        return ""


def _reply(payload):
    # Ends this cell's raw stderr: the host reads up to here before it settles the cell.
    try:
        os.write(_raw_stderr, _SENTINEL.encode("utf-8"))
    except OSError:
        pass
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _real_stdout.buffer.write(("\\n" + _SENTINEL + " " + str(len(body)) + "\\n").encode("utf-8"))
    _real_stdout.buffer.write(body)
    _real_stdout.buffer.flush()


def main():
    execution_count = 0
    for line in _requests:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            continue
        execution_count += 1
        payload, full_stdout = run_cell(request, execution_count)
        payload["stdout_spill_path"] = (
            _spill(full_stdout, "cell_%06d_stdout.txt" % execution_count)
            if payload["stdout_clipped"] else ""
        )
        payload["stdout_spill_after"] = full_stdout[_SPILL_CAP:_SPILL_CAP + 8192]  # for the host, never in the file
        _reply(payload)
        if payload["status"] == "exit":
            break


if __name__ == "__main__":
    main()
'''


class CellAuthority:
    """The approval/context identity of exactly one execute_code cell.

    Interpreter state persists across cells; RPC authority must not. Each cell installs a
    fresh authority captured from the CALLING thread at cell start (what
    ``propagate_context_to_thread`` captures for a per-call RPC thread) and retires it when
    the cell settles, so a late tool call (leaked background thread, raced client write) is
    refused instead of running under a stale approval/session/turn identity.
    """

    def __init__(self, task_id: str, session_id: str | None = None, turn_id: str | None = None,
                 conversation_id: str | None = None):
        self.task_id = task_id
        self.session_id = session_id
        self.turn_id = turn_id
        self.conversation_id = conversation_id
        self.active = True
        self._run = propagate_context_to_thread(self._invoke)

    def retire(self) -> None:
        self.active = False

    def dispatch(self, tool_name: str, tool_args: dict) -> str:
        """Run one tool call under THIS cell's context and callbacks."""
        from tools.registry import tool_error
        if not self.active:
            return tool_error("No active execute_code cell: the cell this kernel call "
                              "belonged to has settled, so its tool authority is retired.")
        return self._run(tool_name, tool_args)

    def _invoke(self, tool_name: str, tool_args: dict) -> str:
        identity: _IdentityKwargs = {}
        if self.session_id is not None:
            identity["session_id"] = self.session_id
        if self.turn_id is not None:
            identity["turn_id"] = self.turn_id
        if self.conversation_id is not None:
            identity["conversation_id"] = self.conversation_id
        return dispatch_sandbox_call(tool_name, tool_args, self.task_id, **identity)


class _BoundedBuffer:
    """Raw fd bytes: the first *cap*, then a notice counting the rest. Head only: these bytes are redacted
    after ``drain``, and a kept tail could start inside a secret whose recognizable prefix was dropped. A
    secret the end of the head goes through is left out."""

    def __init__(self):
        self.lock = threading.Lock()
        self.head, self.omitted, self.after = bytearray(), 0, bytearray()

    def append(self, data: bytes, cap: int) -> None:
        with self.lock:
            kept = data[:max(0, cap - len(self.head))]
            self.head += kept
            self.omitted += len(data) - len(kept)
            self.after += data[len(kept):][:CONTEXT_CHARS - len(self.after)]

    def drain(self) -> str:
        with self.lock:
            head, omitted, after = self.head, self.omitted, self.after
            self.head, self.omitted, self.after = bytearray(), 0, bytearray()
        text = head.decode("utf-8", errors="replace")
        if not omitted:
            return text
        from agent.redact import redact_code_output  # health: allow PLC0415 -- as on main: not loaded with this module
        shown = seal("", text, after.decode("utf-8", errors="replace"), redact_code_output)
        total, omitted = omitted + len(head), omitted + len(text[len(shown):].encode("utf-8"))
        return shown + truncation_notice(omitted, total, unit="bytes")


def _kill_process_group(proc) -> None:
    """Kill the kernel and its whole process tree via agent.deadline.kill_process_tree: SIGTERM
    (killpg + psutil descendant sweep; ``taskkill /T /F`` on Windows, where sig is ignored), then
    wait 5s and SIGKILL survivors. Never raises: falls back to ``proc.kill()``."""
    def _tree_signal(sig) -> None:
        try:
            agent_deadline.kill_process_tree(proc.pid, sig=sig)
        except Exception as e:
            logger.debug("Could not terminate process tree: %s", e, exc_info=True)
            try:
                proc.kill()
            except Exception as e2:
                logger.debug("Could not kill process: %s", e2, exc_info=True)
    _tree_signal(getattr(signal, "SIGTERM", None))
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _tree_signal(getattr(signal, "SIGKILL", None))


class SessionKernel:
    """One live kernel process plus its RPC server and reader threads."""

    def __init__(self, key: tuple):
        self.key, self.owner, self.lock = key, key[0], threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.tmpdir = self.rpc_token = self.sentinel = ""
        self.sock_path: Optional[str] = None
        self.server_sock: Optional[socket.socket] = None
        self.stop_event = threading.Event()
        self.tool_call_log = RpcLog()
        self.cell_log_start = 0
        self.tool_call_counter: list[int] = [0]
        # Cells currently attached (bumped under the registry lock on selection, dropped when the
        # cell settles). Reaping/cap-eviction skip attached kernels: tearing one down mid-spawn
        # rmtree'd the staging dir under the spawner and killed live cells.
        self.attached: int = 0
        # Owned by a live delegate_task child: exempt from LRU eviction (the child's teardown disposes it).
        self.pinned: bool = False
        # Why the kernel this one replaces lost its state; reported by the cell that spawns it, which
        # under parallel cells need not be the cell whose acquire created it.
        self.lost_why: str = ""
        self.response_q: queue.Queue[dict] = queue.Queue()
        self.raw, self.stderr = _BoundedBuffer(), _BoundedBuffer()
        self.stderr_ended = threading.Event()  # this cell's raw stderr is all in ``stderr``
        self.execution_count, self.last_used = 0, time.monotonic()
        self.cell_authority: Optional[CellAuthority] = None

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def dead(self) -> bool:
        """True only once a spawned process has exited. ``proc is None`` is mid-spawn, not dead:
        parallel cells for one owner race the first ``_spawn``, and treating the pending kernel as
        dead made every racer replace it, orphaning the winner's process outside the registry."""
        return self.proc is not None and self.proc.poll() is not None

    def stop(self) -> None:
        """End the cell and its tool calls; the kernel's directory stays until teardown."""
        self.stop_event.set()
        if self.alive():
            _kill_process_group(self.proc)

    def teardown(self) -> None:
        self.stop()
        if self.proc is not None and not _IS_WINDOWS:
            from hermes_cli.process_identity import release_process_group_once_empty
            release_process_group_once_empty(self.proc.pid, proc=self.proc)
        sock, self.server_sock = self.server_sock, None
        try:
            if sock is not None:
                sock.close()
            if self.sock_path:
                os.unlink(self.sock_path)
        except OSError:
            pass
        if self.tmpdir:
            import shutil
            shutil.rmtree(self.tmpdir, ignore_errors=True)


class KernelRegistry:
    """Key -> kernel map plus its lock (shared with the remote registry). Kernels are popped
    under the lock and torn down outside it — teardown may block on the child or the transport."""

    def __init__(self, teardown: Callable[[Any], None]):
        self.kernels: dict[tuple, Any] = {}
        # key -> why the registry dropped that key's kernel on its own (cap eviction, idle reap,
        # death). The owner's next call reports the loss instead of silently starting fresh.
        self.lost: dict[tuple, str] = {}
        self.lock, self._teardown = threading.Lock(), teardown

    def mark_lost(self, key: tuple, why: str) -> None:
        """Remember that *key*'s state is gone and why (caller holds the lock). Bounded: owners that
        never come back must not grow the map for the host's life."""
        self.lost.pop(key, None)
        self.lost[key] = why
        while len(self.lost) > _LOST_KEYS_LIMIT:
            self.lost.pop(next(iter(self.lost)))

    def pop_lost(self, key: tuple, why: str) -> Any:
        """Pop *key*'s kernel and remember why (caller holds the lock)."""
        self.mark_lost(key, why)
        return self.kernels.pop(key)

    def take_lost(self, key: tuple) -> str:
        """Why *key*'s previous kernel was dropped, or ``""``; consumed (caller holds the lock)."""
        return self.lost.pop(key, "")

    def shutdown(self, owner: Optional[str] = None, *, owner_matches: Optional[Callable[[str], bool]] = None) -> None:
        """Tear down every kernel, every kernel one owner (key[0]) holds, or every kernel whose owner
        satisfies ``owner_matches``. A deliberate disposal: pending loss reports for those owners go too."""
        def matches(key: tuple) -> bool:
            return ((owner is None and owner_matches is None) or key[0] == owner
                    or (owner_matches is not None and owner_matches(key[0])))
        with self.lock:
            doomed = [self.kernels.pop(key) for key in list(self.kernels) if matches(key)]
            for key in [key for key in self.lost if matches(key)]:
                del self.lost[key]
        for kernel in doomed:
            self._teardown(kernel)

    def discard(self, key: tuple, kernel: Any, *, lost: str = "") -> None:
        """Drop *kernel*'s registry entry (only if it is still the one registered under *key* —
        never a replacement) and tear the kernel down. With *lost*, the loss is recorded in the
        same critical section as the drop: a concurrent acquire cannot spawn a replacement
        between them without the report, and a kernel a shutdown already removed leaves none."""
        with self.lock:
            if self.kernels.get(key) is kernel:
                self.kernels.pop(key, None)
                if lost:
                    self.mark_lost(key, lost)
        self._teardown(kernel)


_REGISTRY = KernelRegistry(lambda kernel: kernel.teardown())
_KERNELS: dict[tuple, SessionKernel] = _REGISTRY.kernels

# Bounded lifecycle defaults (config: code_execution.max_session_kernels / kernel_idle_timeout).
# A long-lived gateway must never accumulate one live child per finished conversation:
# stable owner id, owner-teardown disposal, idle reaping, max-live bound.
# See #88637.
DEFAULT_MAX_SESSION_KERNELS = 4
_MAX_FRAME_HEADER_BYTES = 64
DEFAULT_KERNEL_IDLE_TIMEOUT = 1800
_LOST_KEYS_LIMIT = 256

_LOST_STATE_NOTES = {
    "evicted": ("The previous session kernel was evicted to stay under code_execution.max_session_kernels "
                "(other sessions needed kernels); state from earlier calls was lost and a fresh kernel was started."),
    "idle": ("The previous session kernel was reaped after code_execution.kernel_idle_timeout seconds idle; "
             "state from earlier calls was lost and a fresh kernel was started."),
    "died": ("The previous session kernel had exited; state from earlier calls was lost and a fresh "
             "kernel was started."),
    "failed": ("The previous session kernel was discarded after an internal error; state from earlier "
               "calls was lost and a fresh kernel was started."),
}


def lost_state_note(why: str) -> str:
    """The model-facing note for a kernel the registry dropped on its own (``KernelRegistry.lost``)."""
    return _LOST_STATE_NOTES.get(why, _LOST_STATE_NOTES["died"])


def _lifecycle_limits() -> tuple[int, int]:
    from tools.code_execution_tool import _load_config
    config = _load_config()
    def limit(key: str, default: int) -> int:
        try:
            return max(1, int(config.get(key, default)))
        except (TypeError, ValueError):
            return default
    return limit("max_session_kernels", DEFAULT_MAX_SESSION_KERNELS), limit("kernel_idle_timeout", DEFAULT_KERNEL_IDLE_TIMEOUT)


_CHILD_OWNER_QUALIFIER = "::child::"


def _resolve_owner(task_id: str) -> str:
    """The stable identity a session kernel belongs to: the conversation's approval session key
    (context-propagated, stable across turns, distinct per session). ``run_agent`` mints a fresh
    task id per turn, so a task-keyed kernel would neither survive the next turn nor be torn down
    with anything; the task id is only the last-resort owner (embeds/tests without a session).

    Delegated children INHERIT the parent's approval session key — without the ``::child::``
    qualifier a child's execute_code would attach to the parent's kernel and read its state
    (verified live, both directions). Children get their own kernels keyed by delegation id, which
    stays fixed when compression rotates the child's session id mid-run.
    """
    try:
        from approval.context import get_current_session_key
        session_key = get_current_session_key(default="")
    except Exception:
        session_key = ""
    owner = session_key or (task_id or "")
    from terminal_backends.hosted_scope import current_sandbox_key
    if sandbox := current_sandbox_key():
        # Session keys are not unique across hosted agents; a kernel belongs to one agent's sandbox.
        owner = f"{sandbox}:{owner}"
    try:
        if is_delegated_child_context():
            from gateway.session_context import get_session_env
            child_id = current_delegation_id() or get_session_env("HERMES_SESSION_ID", "") or (task_id or "")
            owner = f"{owner}{_CHILD_OWNER_QUALIFIER}{child_id}"
    except Exception:
        pass
    return owner


def shutdown_all_kernels() -> None:
    """Kill every session kernel. Registered via atexit; also used by tests."""
    _REGISTRY.shutdown()


def session_close_owner(owner: str) -> str:
    """The exact owner a session boundary disposes in the CURRENT scope. Session keys are not
    unique across hosted agents, so inside a hosted scope the owner carries the bound sandbox
    key (as ``_resolve_owner`` stamps it) and only the current agent's kernels match — never
    another agent's identically-keyed session. Locally there is no sandbox key and the bare
    session key is matched exactly, so an owner is never torn down as another's colon-suffix."""
    from terminal_backends.hosted_scope import current_sandbox_key
    if sandbox := current_sandbox_key():
        owner = f"{sandbox}:{owner}"
    return owner


def shutdown_kernels_for_owner(owner: str) -> None:
    """Dispose every kernel a session owns — wired into ``approval.gate.clear_session``
    so kernels die at the same boundary that clears approval/yolo state (/new, session close).

    See #88637.
    """
    if owner:
        _REGISTRY.shutdown(session_close_owner(owner))


def delegated_child_owner_matcher(child_session_id: str) -> Callable[[str], bool]:
    """Predicate for the kernels a delegate_task child owns (``_resolve_owner`` qualifies a child's
    owner with its delegation session id). Shared with the remote registry."""
    suffix = f"{_CHILD_OWNER_QUALIFIER}{child_session_id}"
    return lambda owner: owner.endswith(suffix)


def shutdown_kernels_for_delegated_child(child_session_id: str) -> None:
    """Dispose a finished child's kernels (local and remote). A child's kernel lives exactly as long as the
    child: pinned against LRU eviction while it runs, torn down here — otherwise finished children's
    kernels squatted the process-wide cap for ``kernel_idle_timeout`` and evicted LIVE children's kernels,
    which then lost their state mid-task with no signal but ``reused: false``."""
    if not child_session_id:
        return
    matcher = delegated_child_owner_matcher(child_session_id)
    _REGISTRY.shutdown(owner_matches=matcher)
    from tools.code_kernel_remote import shutdown_remote_kernels_where
    shutdown_remote_kernels_where(matcher)


atexit.register(shutdown_all_kernels)


def _rpc_forever(kernel: SessionKernel, max_tool_calls: int,
                 sandbox_tools: frozenset) -> None:
    """Serve tool RPC for the kernel's whole life: ``_rpc_server_loop`` returns on disconnect or
    its 300s idle timeout, and a kernel idles longer between cells, so re-accept until teardown
    (the client stub reconnects: HERMES_RPC_PERSISTENT). The serving thread carries NO frozen
    authority — every dispatch routes through the CURRENT cell's ``CellAuthority``."""
    from tools.code_execution_rpc import _rpc_server_loop
    from tools.registry import tool_error
    def _dispatch(tool_name: str, tool_args: dict) -> str:
        authority = kernel.cell_authority
        if authority is None:
            return tool_error("No active execute_code cell: this kernel has no cell authority installed.")
        return authority.dispatch(tool_name, tool_args)
    sock = kernel.server_sock
    if sock is None:
        return
    while not kernel.stop_event.is_set():
        try:
            _rpc_server_loop(sock, "", kernel.tool_call_log, kernel.tool_call_counter,
                             max_tool_calls, sandbox_tools, kernel.stop_event, kernel.rpc_token,
                             dispatch=_dispatch)
        except Exception:
            # This thread is the kernel's only RPC channel; never let one bad connection kill
            # re-accept for the kernel's remaining lifetime.
            if not kernel.stop_event.is_set():
                logger.exception("kernel RPC serving pass failed; re-accepting")


def _stdout_reader(kernel: SessionKernel) -> None:
    """Split the child's stdout into protocol frames and raw passthrough."""
    from tools.code_execution_rpc import MAX_KERNEL_FRAME_BYTES
    assert kernel.proc is not None and kernel.proc.stdout is not None
    stream = kernel.proc.stdout
    read1 = getattr(stream, "read1", stream.read)
    marker = ("\n" + kernel.sentinel + " ").encode("utf-8")
    def raw(data: bytes) -> None:
        # The spill cap, not the inline one: _truncate_stdout_text then sees the real size, says so
        # and saves the full text.
        kernel.raw.append(data, _RUNNER_SPILL_CHARS)
    buf = b""
    while True:
        # read1 returns as soon as any bytes arrive; a plain read(n) on a BufferedReader
        # blocks until n bytes or EOF and would sit on a complete small frame forever.
        chunk = read1(4096)
        if not chunk:
            if buf:
                raw(buf)
            kernel.response_q.put({"status": "kernel-eof"})
            return
        buf += chunk
        while True:
            index = buf.find(marker)
            if index < 0:
                # Keep a marker-sized tail (marker may be split across reads); the rest is raw.
                spill = buf[: -len(marker)] if len(buf) > len(marker) else b""
                if spill:
                    raw(spill)
                    buf = buf[len(spill):]
                break
            if index:
                raw(buf[:index])
            rest = buf[index + len(marker):]
            newline = rest.find(b"\n")
            if newline < 0:
                if len(rest) > _MAX_FRAME_HEADER_BYTES:
                    # Marker plus a long newline-free tail is cell output, not a frame header;
                    # resync so the header bytes cannot grow buf without bound either.
                    raw(marker)
                    buf = rest
                    continue
                buf = buf[index:]
                break
            if newline > _MAX_FRAME_HEADER_BYTES:
                raw(marker)
                buf = rest
                continue
            try:
                length = int(rest[:newline])
            except ValueError:
                # Not a real frame header (user output containing the marker bytes): raw.
                raw(marker)
                buf = rest
                continue
            if length <= 0 or length > MAX_KERNEL_FRAME_BYTES:
                # A cell can print marker bytes; a bogus length would make the reader buffer an
                # unbounded body. Treat as output and resync.
                raw(marker)
                buf = rest
                continue
            body = rest[newline + 1:]
            while len(body) < length:
                more = read1(length - len(body))
                if not more:
                    kernel.response_q.put({"status": "kernel-eof"})
                    return
                body += more
            try:
                kernel.response_q.put(json.loads(body[:length].decode("utf-8", errors="replace")))
            except ValueError:
                # A real frame is always valid JSON; an unparseable body is forged cell output.
                # Emit it and resync so one forged frame cannot kill the kernel.
                raw(body[:length])
            buf = body[length:]


def _stderr_reader(kernel: SessionKernel) -> None:
    from tools.code_execution_tool import MAX_STDERR_BYTES
    assert kernel.proc is not None and kernel.proc.stderr is not None
    read1 = getattr(kernel.proc.stderr, "read1", kernel.proc.stderr.read)
    marker, buf = kernel.sentinel.encode("utf-8"), b""
    while chunk := read1(4096):
        *ended, buf = (buf + chunk).split(marker)
        for cell in ended:
            kernel.stderr.append(cell, MAX_STDERR_BYTES)
            kernel.stderr_ended.set()
        # Hold back only what may be the start of a marker split across reads.
        held = next(n for n in range(min(len(buf), len(marker) - 1), -1, -1) if buf.endswith(marker[:n]))
        kernel.stderr.append(buf[:len(buf) - held], MAX_STDERR_BYTES)
        buf = buf[len(buf) - held:]
    kernel.stderr.append(buf, MAX_STDERR_BYTES)
    kernel.stderr_ended.set()


def _bind_rpc_socket(kernel: SessionKernel) -> str:
    """Bind the tool-RPC listener: loopback TCP on Windows, 0600 UDS elsewhere."""
    if _IS_WINDOWS:
        kernel.sock_path = None
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.bind(("127.0.0.1", 0))
        host, port = server_sock.getsockname()[:2]
        rpc_endpoint = f"tcp://{host}:{port}"
    else:
        from hermes_constants import socket_safe_tmpdir
        sock_tmpdir = socket_safe_tmpdir()
        rpc_endpoint = kernel.sock_path = os.path.join(sock_tmpdir, f"hermes_rpc_{uuid.uuid4().hex}.sock")
        server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server_sock.bind(kernel.sock_path)
        os.chmod(kernel.sock_path, 0o600)
    server_sock.listen(1)
    kernel.server_sock = server_sock
    return rpc_endpoint


def _parent_process_handle(child_env: dict[str, str]):
    """Windows: open an inheritable SYNCHRONIZE handle to this process for the kernel's parent-death
    watchdog. Returns (handle, CloseHandle, startupinfo) or (None, None, None); fails open."""
    if sys.platform != "win32":
        return None, None, None
    handle = close = startupinfo = None
    try:
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcessId.argtypes = []
        kernel32.GetCurrentProcessId.restype = wintypes.DWORD
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        close = kernel32.CloseHandle
        # SYNCHRONIZE; inherited only by the explicitly allow-listed child.
        handle = kernel32.OpenProcess(0x00100000, True, kernel32.GetCurrentProcessId())
        if handle:
            child_env["HERMES_KERNEL_PARENT_PROCESS_HANDLE"] = str(int(handle))
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.lpAttributeList = {"handle_list": [int(handle)]}
    except (AttributeError, ImportError, OSError, TypeError, ValueError):
        if handle and close is not None:
            close(handle)
        child_env.pop("HERMES_KERNEL_PARENT_PROCESS_HANDLE", None)
        handle = close = startupinfo = None
    return handle, close, startupinfo


def _spawn(kernel: SessionKernel, *, child_python: str, child_cwd: str,
           sandbox_tools: frozenset, max_tool_calls: int, task_id: str = "") -> None:
    from tools.code_execution_env import _build_child_env
    from tools.code_execution_tool import generate_hermes_tools_module
    kernel.tmpdir = tempfile.mkdtemp(prefix="hermes_kernel_")
    kernel.rpc_token = secrets.token_urlsafe(32)
    kernel.sentinel = "@@HERMES-KERNEL-" + secrets.token_urlsafe(16) + "@@"
    rpc_endpoint = _bind_rpc_socket(kernel)
    for name, src in (("hermes_tools.py", generate_hermes_tools_module(list(sandbox_tools))),
                      ("hermes_kernel_runner.py", KERNEL_RUNNER_SOURCE)):
        Path(kernel.tmpdir, name).write_text(src, encoding="utf-8")
    child_env = _build_child_env(rpc_endpoint=rpc_endpoint, rpc_token=kernel.rpc_token,
                                 tmpdir=kernel.tmpdir, child_python=child_python)
    child_env["HERMES_KERNEL_SENTINEL"] = kernel.sentinel
    # Full clipped stdout spills to the kernel's tmpdir so the agent can read_file the middle.
    child_env["HERMES_KERNEL_SPILL_DIR"] = kernel.tmpdir
    # Generated client reconnects after the RPC server's 300s idle timeout between cells.
    child_env["HERMES_RPC_PERSISTENT"] = "1"
    # Owner death: Windows inherits a SYNCHRONIZE handle to this process for the runner's watchdog.
    parent_handle, close_handle, startupinfo = _parent_process_handle(child_env) if _IS_WINDOWS else (None, None, None)
    # POSIX: spawn_owned makes the kernel lead its own group, which everything a cell spawns joins,
    # and hands that group to the owner-death supervisor: the whole group dies the moment this
    # process dies, by any cause. A kernel-only death pipe let a cell's subprocesses outlive the host.
    from hermes_cli.process_identity import spawn_owned
    try:
        kernel.proc = spawn_owned(
            [*agent_job_prefix(program=child_python), child_python, os.path.join(kernel.tmpdir, "hermes_kernel_runner.py")], purpose="code-kernel",
            # Strict mode passes an empty cwd: the kernel's staging dir plays the per-call tmpdir's role.
            cwd=child_cwd or kernel.tmpdir, env=child_env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if _IS_WINDOWS else 0,
            close_fds=True, startupinfo=startupinfo,
        )
    finally:
        if parent_handle and close_handle is not None:
            close_handle(parent_handle)
    # Deliberately NOT propagate_context_to_thread: that would freeze the spawning cell's
    # context/callbacks into the server thread for life. Authority is rebound per cell.
    for target, args in ((_rpc_forever, (kernel, max_tool_calls, sandbox_tools)),
                         (_stdout_reader, (kernel,)), (_stderr_reader, (kernel,))):
        threading.Thread(target=target, args=args, daemon=True).start()
    _ensure_background_reaper()


def _pop_idle_expired(now: float, idle_timeout: float) -> list[SessionKernel]:
    """Pop (caller holds ``_REGISTRY.lock``) every kernel idle past *idle_timeout*. Kernels with
    attached cells are skipped: the last cell out tears them down."""
    return [_REGISTRY.pop_lost(k, "idle") for k in list(_KERNELS)
            if _KERNELS[k].attached == 0 and now - _KERNELS[k].last_used > idle_timeout]


def _acquire_kernel(key: tuple, reset: bool, *, pinned: bool = False) -> tuple[SessionKernel, bool]:
    """Look up or register the kernel for *key*; returns (kernel, state_reset). A kernel registered
    here in place of one whose state is gone without a reset carries the reason in ``lost_why``
    (``reset=True`` reports ``state_reset`` instead). Every entry also
    sweeps idle-expired kernels and enforces the process-wide LRU cap (doomed kernels are popped
    under the lock, torn down outside it), so a long-lived host stays bounded. ``pinned`` kernels
    (live delegate_task children) are exempt from the cap: their lifetime is the child's, ended by
    ``shutdown_kernels_for_delegated_child``, so the cap has nothing to bound for them."""
    cap, idle_timeout = _lifecycle_limits()
    with _REGISTRY.lock:
        expired = _pop_idle_expired(time.monotonic(), idle_timeout)
        kernel = _KERNELS.get(key)
        lost_why = _REGISTRY.take_lost(key)
        state_reset = kernel is not None and reset
        if kernel is not None and (reset or kernel.dead()):
            lost_why = "died"
            dropped = _KERNELS.pop(key)
            if dropped.attached == 0:
                expired.append(dropped)
            kernel = None
        if reset:
            lost_why = ""
        if kernel is None:
            kernel = _KERNELS[key] = SessionKernel(key)
            kernel.pinned, kernel.lost_why = pinned, lost_why
        kernel.last_used = time.monotonic()
        kernel.attached += 1
        unpinned = [k for k in _KERNELS if not _KERNELS[k].pinned]
        by_age = sorted((k for k in unpinned if k != key and _KERNELS[k].attached == 0),
                        key=lambda k: _KERNELS[k].last_used)
        expired.extend(_REGISTRY.pop_lost(k, "evicted") for k in by_age[: max(0, len(unpinned) - cap)])
    for doomed in expired:
        doomed.teardown()
    return kernel, state_reset


# The acquire-path sweep above only fires on the NEXT kernel request. A host that stays
# alive but stops executing anything (a pids-exhausted container whose tool dispatch is
# fail-closed) never acquires again, so idle kernels and their thread pools survive
# indefinitely (#117169). One low-frequency daemon thread reapplies the same criteria on
# its own schedule, independent of tool traffic, and also sweeps staging dirs that
# outlived a host which died without cleanup (SIGKILL / container restart).
_STALE_STAGING_DIR_AGE = 7 * 86400
_REAPER_INTERVAL_FLOOR, _REAPER_INTERVAL_CEIL = 30.0, 300.0
_REAPER_STARTED = False


def _sweep_stale_staging_dirs(now: Optional[float] = None) -> int:
    """Remove ``hermes_kernel_*`` staging dirs untouched for over a week. A live host
    rmtrees each dir within one idle timeout of the kernel's last use, so a week-old
    dir belongs to a host that died before its cleanup could run; younger dirs are left
    alone because a concurrently running host's live kernel may own one. rmtree never
    follows symlinks, so a planted link is rejected rather than chased."""
    now = time.time() if now is None else now
    removed = 0
    for path in glob.glob(os.path.join(tempfile.gettempdir(), "hermes_kernel_*")):
        try:
            if now - os.path.getmtime(path) > _STALE_STAGING_DIR_AGE:
                # No ignore_errors: a rejected symlink (or a half-removed dir) must not
                # count as swept — it stays for the next pass instead.
                shutil.rmtree(path)
                removed += 1
        except OSError:
            continue
    return removed


def _reap_once() -> None:
    """One background pass: the acquire-path idle criteria, then the stale-dir sweep."""
    _, idle_timeout = _lifecycle_limits()
    with _REGISTRY.lock:
        expired = _pop_idle_expired(time.monotonic(), idle_timeout)
    for doomed in expired:
        doomed.teardown()
    _sweep_stale_staging_dirs()


def _ensure_background_reaper() -> None:
    """Start the reaper once per process (on the first kernel spawn)."""
    global _REAPER_STARTED
    with _REGISTRY.lock:
        if _REAPER_STARTED:
            return
        _REAPER_STARTED = True
    threading.Thread(target=_background_reaper, daemon=True,
                     name="hermes-kernel-idle-reaper").start()


def _background_reaper() -> None:
    while True:
        _, idle_timeout = _lifecycle_limits()
        time.sleep(min(_REAPER_INTERVAL_CEIL,
                       max(_REAPER_INTERVAL_FLOOR, idle_timeout / 6.0)))
        try:
            _reap_once()
        except Exception:
            logger.exception("kernel idle reaper pass failed; retrying next interval")


def _await_cell(kernel: SessionKernel, timeout: int, is_interrupted,
                request_id: str = "") -> tuple[str, dict[str, Any]]:
    """Wait for the cell's reply; returns (host status, payload). Reply frames carry the
    request's id; anything else (stale or forged frames) is skipped."""
    deadline = time.monotonic() + timeout if timeout else None
    while True:
        if is_interrupted():
            return "interrupted", {}
        if deadline is not None and time.monotonic() > deadline:
            return "timeout", {}
        try:
            payload = kernel.response_q.get(timeout=0.05)
        except queue.Empty:
            continue
        if payload.get("status") in ("kernel-eof", "protocol-error"):
            return "error", payload
        if request_id and payload.get("id") != request_id:
            continue
        return "success", payload


def stale_modules_warning(payload: dict[str, Any]) -> str:
    """Tell the model which modules this kernel imported before they were edited on disk."""
    reported = payload.get("stale_modules")
    # The list comes from the cell process: keep only dotted identifiers.
    names = [name for name in (reported if isinstance(reported, list) else [])
             if isinstance(name, str) and len(name) <= 200 and all(part.isidentifier() for part in name.split("."))]
    if not names:
        return ""
    from agent.redact import redact_sensitive_text
    # Redacted like the cell's stdout: a module name is cell-chosen text.
    shown = redact_sensitive_text(", ".join(names[:8]), code_file=True) + (
        f" and {len(names) - 8} more" if len(names) > 8 else "")
    return (f"Edited on disk after this kernel imported it: {shown}. If this cell used it without "
            "reloading, it ran the OLD code. Run importlib.reload(<module>) (and re-import any names "
            "taken from it), or call again with reset=true to start from fresh imports.")


def _with_stderr(stdout_text: str, stderr_text: str) -> str:
    return stdout_text + "\n--- stderr ---\n" + stderr_text


def _sanitize_cell_spill(kernel: SessionKernel, cell_spill: str, after: str = "") -> str:
    """Re-publish a runner-side stdout spill through the host spill writer: read the raw
    file (confined to the kernel tmpdir, non-blocking, regular files only, size-capped),
    hand it to ``_spill_full_stdout`` for the same ANSI-strip + redaction the inline
    result gets plus a digest path under cache/exec, then drop the raw tmpdir copy on
    every outcome so unredacted bytes do not linger for the kernel's remaining life.
    Returns the published path, or "" on any failure.

    Publishing under cache/exec instead of reusing the tmpdir path keeps the advertised
    path valid after kernel teardown and out of the directory cells can write."""
    try:
        path = Path(cell_spill)
        tmpdir = getattr(kernel, "tmpdir", "")
        # Cell code runs arbitrary Python in this kernel and the reply frame itself is
        # forgeable, so the leaf must RESOLVE to a direct child of the resolved tmpdir:
        # '..' or a symlinked intermediate (tmpdir/link/../victim) must not redirect
        # the open or the cleanup unlink onto a host file.
        real_tmp = os.path.realpath(tmpdir) if tmpdir else ""
        if not real_tmp or os.path.realpath(path) != os.path.join(real_tmp, path.name):
            return ""
        try:
            dfd = os.open(real_tmp, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        except (AttributeError, NotImplementedError, OSError):
            dfd = -1  # Windows lacks dir_fd; the realpath gate above still applies
        try:
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(path.name, flags, dir_fd=dfd) if dfd >= 0 else os.open(path, flags)
            try:
                # This runs under kernel.lock outside the cell timeout: a swapped-in
                # FIFO would park the tool thread at open/read forever, and a huge file
                # would OOM the redaction regexes, so only a bounded regular file reads.
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_size > _CELL_SPILL_READ_CAP:
                    return ""
                fh = os.fdopen(fd, "r", encoding="utf-8-sig", errors="replace")
                fd = -1  # fh owns the descriptor from here
                with fh:
                    raw = fh.read(_CELL_SPILL_READ_CAP + 1)
            finally:
                if fd >= 0:
                    os.close(fd)
            from tools.code_execution_tool import _spill_full_stdout
            from agent.redact import redact_code_output  # health: allow PLC0415 -- as on main: not loaded with this module
            raw = capped_spill(raw, after, "\n\n[... spill capped ...]", redact_code_output)
            return _spill_full_stdout(raw) or ""
        finally:
            # Drop the raw tmpdir copy either way; through dir_fd when we have one so
            # the unlink cannot escape tmpdir even if a cell replanted an intermediate
            # link between the realpath check and now.
            try:
                if dfd >= 0:
                    os.unlink(path.name, dir_fd=dfd)
                else:
                    os.unlink(path)
            except OSError:
                pass
            if dfd >= 0:
                os.close(dfd)
    except Exception:
        logger.debug("Failed to republish cell stdout spill %s", cell_spill, exc_info=True)
        return ""


def live_output_payload(text: str) -> dict[str, Any]:
    """The reply a killed cell never sent, from the *text* it mirrored; says so when more was printed."""
    shown, after = text[:_LIVE_OUTPUT_CHARS], text[_LIVE_OUTPUT_CHARS:]
    if after:
        shown = captured_stream({"stdout": shown, "stdout_after": after}, "stdout")
        shown += f"\n\n... [OUTPUT TRUNCATED - only the first {_LIVE_OUTPUT_CHARS:,} chars were kept] ...\n"
    return {"stdout": shown, "stdout_clipped": bool(after)}


def _read_live_output(kernel: SessionKernel) -> str:
    """What a cell that never replied had printed. Cell code can replace the file, so only a
    bounded regular file is read (a FIFO would park this thread)."""
    try:
        fd = os.open(os.path.join(kernel.tmpdir or "", _LIVE_OUTPUT_NAME),
                     os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as fh:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return ""
            return fh.read(_CELL_SPILL_READ_CAP).decode("utf-8", errors="replace")
    except OSError:
        return ""


def _cell_result(kernel: SessionKernel, key: tuple, status: str, payload: dict[str, Any], *,
                 timeout: int, sandbox_tools: frozenset, reused: bool,
                 state_reset: bool, exec_start: float, lost_why: str = "") -> dict[str, Any]:
    """Assemble the tool result for one settled cell (disposing the kernel where the contract says so)."""
    from tools.code_execution_tool import (
        _sandbox_failure_hint, _sanitize_output_text, _truncate_stdout_text,
    )
    def clean(text: str) -> str:
        return _sanitize_output_text(text)
    in_flight = in_flight_fields(kernel.tool_call_log)  # snapshot before teardown can finish a call
    if status in ("timeout", "interrupted"):
        # No safe way to interrupt one cell in place: kill the kernel, report the loss, respawn next call.
        kernel.stop()  # first: nothing may run past the limit while its output is read
        payload = {**payload, **live_output_payload(_read_live_output(kernel))}
        _REGISTRY.discard(key, kernel)
    duration = round(time.monotonic() - exec_start, 2)
    kernel.execution_count = int(payload.get("execution_count", kernel.execution_count + 1))
    stderr_raw = kernel.stderr.drain()
    stdout_text, stdout_metadata = _truncate_stdout_text(clean(captured_stream(payload, "stdout") + kernel.raw.drain()))
    cell_stderr = clean(captured_stream(payload, "stderr") + stderr_raw)
    cell_status = payload.get("status", "")
    result: dict[str, Any] = {
        "status": status, "output": stdout_text, "exit_code": 0,
        "tool_calls_made": kernel.tool_call_counter[0], "duration_seconds": duration,
        "kernel": {"mode": "session", "reused": reused,
                   "execution_count": kernel.execution_count, "state_reset": state_reset},
    }
    if lost_why:
        result["kernel"].update(state_lost=True, note=lost_state_note(lost_why))
    result.update(stdout_metadata)
    tool_errors = tool_errors_since(kernel.tool_call_log, kernel.cell_log_start)
    if tool_errors:
        result["tool_errors"] = tool_errors
    # Cell-side spill (runner clipped before replying): the runner writes raw stdout, so
    # _sanitize_cell_spill re-publishes it sanitized under cache/exec before the path is
    # advertised. When it fails the host-side spill of the clipped head (set above by
    # _truncate_stdout_text) is still a valid, sanitized page target; say so rather than
    # leaving a path the warning never mentions.
    cell_spill = str(payload.get("stdout_spill_path", "") or "")
    if cell_spill and payload.get("stdout_clipped"):
        published = _sanitize_cell_spill(kernel, cell_spill, str(payload.get("stdout_spill_after") or ""))
        if published:
            result["stdout_spill_path"] = published
            saved = f"FULL output saved to {published} ;"
            if payload.get("stdout_spill_after"):  # the runner's file stops at its cap, more followed
                result["stdout_spill_capped"] = True
                saved = (f"Only the start of the output was saved to {published}: the file is INCOMPLETE, "
                         "so treat it as partial;")
            result["warning"] = (
                f"Cell stdout exceeded the inline cap; head shown. {saved} "
                f"{saved_output_advice(published)} "
                "(Kernel state persists: printing a narrower slice next call is often cheaper.)"
            )
        elif result.get("stdout_spill_path"):
            host_spill = result["stdout_spill_path"]
            result["warning"] = (
                "Cell stdout exceeded the inline cap; head shown. Only the first part of "
                f'the output was saved to {host_spill}; page it with '
                f'read_file(path="{host_spill}", offset=...) and re-run with a narrower '
                "output slice for the omitted middle."
            )
        else:
            result["warning"] = (
                "Cell stdout exceeded the inline cap; head shown. "
                "Re-run with a narrower output slice for the omitted middle."
            )
    elif payload.get("stdout_clipped"):  # a killed cell: the text came from its capped live file
        result["warning"] = f"Only the first {_LIVE_OUTPUT_CHARS:,} chars the cell printed were kept."
        if path := result.get("stdout_spill_path"):
            result["stdout_spill_capped"] = True
            result["warning"] += f" The file at {path} is INCOMPLETE too."
    stale_warning = stale_modules_warning(payload)
    if stale_warning:
        result["warning"] = " ".join(filter(None, [result.get("warning"), stale_warning]))
    if status == "timeout":
        message = (f"Cell timed out after {timeout}s; the session kernel was killed and its "
                   "state was lost. The next execute_code call starts a fresh kernel.")
        result.update(exit_code=-1, error=message,
                      output=(stdout_text + "\n\n⏰ " + message) if stdout_text else ("⏰ " + message))
    elif status == "interrupted":
        from tools.code_execution_tool import _format_interrupted_output
        result.update(exit_code=-1, output=_format_interrupted_output(stdout_text),
                      error="Interrupted; the session kernel was killed and its state was lost.")
    elif cell_status == "error":
        trace = clean(str(payload.get("traceback", "")))
        result.update(status="error", exit_code=1, error=trace or "Cell raised an exception.",
                      output=_with_stderr(stdout_text, cell_stderr + trace) if (cell_stderr or trace) else stdout_text)
        hint = _sandbox_failure_hint(trace, enabled_tools=sandbox_tools)
        if hint:
            result["hint"] = hint
    elif cell_status == "exit":
        # The cell called sys.exit(): honor it as end-of-kernel.
        _REGISTRY.discard(key, kernel)
        result["kernel"]["ended"] = True
        if cell_stderr:
            result["output"] = _with_stderr(stdout_text, cell_stderr)
    elif status == "error":
        _REGISTRY.discard(key, kernel)
        result.update(exit_code=-1, error="The session kernel died while running the cell"
                      + (": " + clean(stderr_raw).strip() if stderr_raw.strip() else "."))
    elif cell_stderr:
        result["output"] = _with_stderr(stdout_text, cell_stderr)
    if result["status"] != "success":
        result.update(in_flight or in_flight_fields(kernel.tool_call_log))
    return result


def _cwd_fallback_fields(missing_cwd: str, *ran_in: Any) -> dict[str, str]:
    """The terminal tool's ``cwd_fallback`` notice for a cell whose expected directory is gone:
    without it a script's relative paths silently read and write somewhere else. It names the
    first known directory of *ran_in*: the one the runner reported for this cell (a session
    kernel keeps an earlier cell's ``os.chdir``), else where the kernel was started."""
    if not missing_cwd:
        return {}
    used = next((str(directory) for directory in ran_in if directory), "")
    note = _cwd_fallback_note({"requested": missing_cwd, "used": used}, ran="script")
    return {"cwd_fallback": note} if note else {}


@script_stop_scope()
def execute_in_session_kernel(
    code: str, *, task_id: str, mode: str, child_python: str, child_cwd: str,
    sandbox_tools: frozenset, timeout: int, max_tool_calls: int, reset: bool, is_interrupted,
    session_id: str | None = None, turn_id: str | None = None, conversation_id: str | None = None,
    missing_cwd: str = "",
) -> str:
    """Run one cell in the (owner, profile, mode, python, tools) session kernel. The owner is the
    session key (``_resolve_owner``), not the per-turn task id, so state survives across turns. The
    profile is part of the key because two profiles can hold the same session id (after a restore),
    and a kernel keeps the variables and the environment of the profile it was started for."""
    # One physical directory for spawn and every cell: a lexical abspath would collapse ``..``
    # after a symlink, which the OS does not.
    child_cwd = os.path.realpath(child_cwd) if child_cwd else ""
    # A relative interpreter (relative VIRTUAL_ENV) names a different python in each directory:
    # anchor it where it would launch so the key and the spawn mean the same binary. The final
    # executable is NOT realpath'd: venv pythons are symlinks to one shared base interpreter.
    if not os.path.isabs(child_python):
        child_python = os.path.join(child_cwd or os.getcwd(), child_python)
    key = (_resolve_owner(task_id) or "", hermes_home_key(), mode, child_python, tuple(sorted(sandbox_tools)))
    exec_start = time.monotonic()
    kernel, state_reset = _acquire_kernel(key, reset, pinned=is_delegated_child_context())
    try:
        return _run_cell(kernel, key, code, task_id=task_id, child_python=child_python, child_cwd=child_cwd,
                         sandbox_tools=sandbox_tools, timeout=timeout, max_tool_calls=max_tool_calls,
                         is_interrupted=is_interrupted, exec_start=exec_start, state_reset=state_reset,
                         session_id=session_id, turn_id=turn_id, conversation_id=conversation_id,
                         missing_cwd=missing_cwd)
    finally:
        with _REGISTRY.lock:
            kernel.attached -= 1
            kernel.last_used = time.monotonic()
            # Dropped from the registry (reset/dead/reaped) while cells were still attached:
            # the last one out owns the teardown.
            orphaned = kernel.attached == 0 and _KERNELS.get(key) is not kernel
        if orphaned:
            kernel.teardown()


def _run_cell(kernel: SessionKernel, key: tuple, code: str, *, task_id: str, child_python: str,
              child_cwd: str, sandbox_tools: frozenset, timeout: int, max_tool_calls: int,
              is_interrupted, exec_start: float, state_reset: bool,
              session_id: str | None = None, turn_id: str | None = None,
              conversation_id: str | None = None, missing_cwd: str = "") -> str:
    reused, lost_why = True, ""
    # Captured on the calling thread BEFORE the cell runs (the snapshot a per-call RPC thread
    # would get) and installed on the kernel so RPC dispatches under THIS cell's identity.
    authority = CellAuthority(task_id, session_id, turn_id, conversation_id)
    with kernel.lock:
        try:
            if kernel.proc is None:
                # The spawning cell owns the report, so it always rides on a reused=false result.
                reused, lost_why, kernel.lost_why = False, kernel.lost_why, ""
                _spawn(kernel, task_id=task_id, child_python=child_python, child_cwd=child_cwd,
                       sandbox_tools=sandbox_tools, max_tool_calls=max_tool_calls)
            assert kernel.proc is not None and kernel.proc.stdin is not None
            staging_dir = kernel.tmpdir  # read before the result is assembled: a timeout tears the kernel down
            # Per-cell tool budget: the RPC loop enforces counter < max; reset without restarting.
            kernel.tool_call_counter[0] = 0
            kernel.tool_call_log.limit_error = None
            kernel.cell_log_start = len(kernel.tool_call_log)
            kernel.raw.drain(), kernel.stderr.drain()  # raw output leaked between cells belongs to no cell
            kernel.stderr_ended.clear()
            # Stale or forged frames from an earlier cell are not this cell's reply; drop them
            # so they cannot mis-attribute results.
            while not kernel.response_q.empty():
                kernel.response_q.get_nowait()
            kernel.cell_authority = authority
            # Absolute, and never empty: a relative TERMINAL_CWD must not re-apply inside the kernel,
            # and with no usable rung the cell moves back to the staging dir the kernel launched in.
            cell_cwd = child_cwd or kernel.tmpdir  # already physical and absolute
            request_id = uuid.uuid4().hex
            kernel.proc.stdin.write((json.dumps({"id": request_id, "code": code, "cwd": cell_cwd}) + "\n").encode("utf-8"))
            kernel.proc.stdin.flush()
            status, payload = _await_cell(kernel, timeout, is_interrupted, request_id)
            if status not in ("timeout", "interrupted"):
                kernel.stderr_ended.wait(_STDERR_END_WAIT_S)
            result = _cell_result(
                kernel, key, status, payload,
                timeout=timeout, sandbox_tools=sandbox_tools, reused=reused,
                state_reset=state_reset, lost_why=lost_why, exec_start=exec_start,
            )
            result.update(_cwd_fallback_fields(missing_cwd, payload.get("cwd"), child_cwd, staging_dir))
            return json.dumps(result, ensure_ascii=False)
        except Exception as exc:  # pragma: no cover - defensive parity with per-call
            from tools.code_execution_tool import _error_result
            logger.error("session kernel failed: %s: %s", type(exc).__name__, exc, exc_info=True)
            # The error result carries no kernel report: leave it for this key's next call.
            _REGISTRY.discard(key, kernel, lost=(lost_why or "failed") if (lost_why or reused) else "")
            return _error_result(str(exc), tool_calls_made=kernel.tool_call_counter[0],
                                 duration=round(time.monotonic() - exec_start, 2))
        finally:
            # The cell has settled on every path: its tool authority retires with it, so
            # nothing the cell left running can dispatch under it.
            authority.retire()
