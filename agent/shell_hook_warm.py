"""Run opted-in Python shell hooks in warm worker processes instead of a new interpreter per firing.

A new Python costs about 50 ms on Windows before a hook does any work, and one terminal call can
fire six to eight hooks. ``run`` sends a ``<python> script.py [args]`` command to a pooled
``shell_hook_worker`` started with that same interpreter and returns ``spawn_hook``'s result dict, or
``None`` to have ``spawn_hook`` start the hook the usual way.

Only a script that carries the line ``# hermes-shell-hook: warm`` near its top runs warm. By that
line its author promises the script answers only through ``sys.stdin``/``sys.stdout``/``sys.stderr``
and ``sys.exit`` (or returning normally), and relies on nothing a process gives only once: no
child process that writes to the hook's inherited stdout/stderr or reads its stdin, no
``fileno()``, ``open(0)``, ``os.write(1|2)`` or ``msvcrt.setmode`` on the std streams, no
``os._exit``, ``atexit``, ``sys.excepthook``, signal handlers, threads that outlive the script, no
process-wide settings it set earlier (logging, warnings, recursion limit, umask, locale, tracing,
urllib openers), and no lock files or checks keyed on its process id. Children with captured
output (``subprocess.run(..., capture_output=True)``) are fine. Each script has its own workers; a
worker is closed after a job that left a thread, an exit or logging handler, or loaded a compiled
extension module, and that script then starts the usual way for ten minutes (importing ``logging``
or creating a ``tempfile.TemporaryDirectory`` therefore forfeits the warm start).
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional

from hermes_cli._subprocess_compat import kill_process_tree

logger = logging.getLogger(__name__)

WARM_MARKER = "# hermes-shell-hook: warm"
_MARKER_SCAN_BYTES = 4096
_WORKER_SCRIPT = str(Path(__file__).with_name("shell_hook_worker.py"))
_PYTHON_NAME_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.IGNORECASE)
_MAX_IDLE_PER_KEY = 2
_pool: dict[tuple, list[_Worker]] = {}
# Until when (monotonic) an interpreter whose worker failed before "ready", or a script whose job
# retired its worker, starts its hooks the usual way: a warm start would only cost time there.
_cold_until: dict[tuple, float] = {}
_COLD_SECONDS = 600
_pool_lock = threading.Lock()


class _Lost(Exception):
    """The worker's pipe closed; ``started`` says whether it had begun the job."""

    def __init__(self, started: bool) -> None:
        super().__init__(started)
        self.started = started


class _Worker:
    def __init__(self, python: str, env: dict[str, str], popen_kwargs: dict[str, Any]) -> None:
        # detached-spawn: ok — pooled hook runner; a timed-out job kills its whole tree (kill_process_tree)
        self.proc = subprocess.Popen([python, _WORKER_SCRIPT], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, env=env, cwd=os.path.dirname(_WORKER_SCRIPT),
                                     **popen_kwargs)
        self.ready = False
        self._replies: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._read, name="shell-hook-warm-reader", daemon=True).start()

    def _read(self) -> None:
        try:
            for line in self.proc.stdout:
                self._replies.put(line)
        except (OSError, ValueError):  # the pipe broke, or kill() closed it while this thread was reading
            logger.debug("warm shell hook runner's pipe closed", exc_info=True)
        self._replies.put(None)

    def send(self, job: dict[str, Any]) -> None:
        try:
            self.proc.stdin.write(json.dumps(job).encode() + b"\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise _Lost(False) from exc

    def reply(self, deadline: float, *, started: bool) -> dict[str, Any]:
        try:
            line = self._replies.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            raise TimeoutError from None
        if line is None:
            raise _Lost(started)
        return json.loads(line)

    def close(self) -> None:
        try:
            self.proc.stdin.close()  # end of input: the worker leaves its loop
            self.proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            self.kill()

    def kill(self) -> None:
        if self.proc.poll() is None:  # never by pid once reaped: the pid may belong to another process
            kill_process_tree(self.proc)
        for pipe in (self.proc.stdin, self.proc.stdout):
            with contextlib.suppress(OSError):  # unsent bytes for a dead process
                pipe.close()


def _opted_in(script: str) -> bool:
    try:
        with open(script, "rb") as fh:
            head = fh.read(_MARKER_SCAN_BYTES)
    except OSError:
        return False
    return any(line.strip() == WARM_MARKER.encode() for line in head.splitlines())


def _eligible(argv: list[str]) -> bool:
    """``<absolute python> <opted-in .py> [args]``; interpreter flags or any other program run the usual way."""
    return (len(argv) >= 2 and os.path.isabs(argv[0]) and bool(_PYTHON_NAME_RE.match(os.path.basename(argv[0])))
            and os.path.isfile(argv[0]) and argv[1].lower().endswith(".py") and os.path.isfile(argv[1])
            and _opted_in(argv[1]))


def _take(key: tuple) -> Optional[_Worker]:
    dead = []
    worker = None
    with _pool_lock:
        idle = _pool.get(key, [])
        while idle and worker is None:
            candidate = idle.pop()
            if candidate.proc.poll() is None:
                worker = candidate
            else:
                dead.append(candidate)
    for candidate in dead:
        candidate.kill()
    return worker


def _give_back(key: tuple, worker: _Worker) -> None:
    with _pool_lock:
        idle = _pool.setdefault(key, [])
        if len(idle) < _MAX_IDLE_PER_KEY:
            idle.append(worker)
            return
    worker.close()


def shutdown() -> None:
    """Close every idle worker (tests; workers also exit on their own when this process ends)."""
    with _pool_lock:
        workers = [w for idle in _pool.values() for w in idle]
        _pool.clear()
        _cold_until.clear()
    for worker in workers:
        worker.close()


def _text(field: str) -> str:
    """Decode like ``Popen(text=True, encoding='utf-8', errors='replace').communicate()``."""
    data = base64.b64decode(field).decode("utf-8", "replace")
    return data.replace("\r\n", "\n").replace("\r", "\n")


def run(argv: list[str], stdin_json: str, timeout: float, env: dict[str, str],
        popen_kwargs: dict[str, Any]) -> Optional[dict[str, Any]]:
    """``spawn_hook``'s result for ``argv`` run in a warm worker, or ``None`` to start it the usual way."""
    if not _eligible(argv):
        return None
    try:
        cwd = os.getcwd()
    except OSError:
        return None
    # Per script, so one script's leftovers never meet another's; interpreter-startup settings
    # (PYTHONPATH, PYTHONUTF8, ...) are fixed when a worker starts.
    python = os.path.normcase(argv[0])
    key = (python, os.path.normcase(os.path.abspath(argv[1])),
           tuple(sorted((k, v) for k, v in env.items() if k.upper().startswith("PYTHON"))))
    now = time.monotonic()
    if max(_cold_until.get(key[::2], 0.0), _cold_until.get(key, 0.0)) > now:
        return None
    t0 = time.monotonic()
    deadline = t0 + timeout
    result: dict[str, Any] = {"returncode": None, "stdout": "", "stderr": "", "timed_out": False,
                              "elapsed_seconds": 0.0, "error": None}
    worker = _take(key)
    try:
        if worker is None:
            try:
                worker = _Worker(argv[0], env, popen_kwargs)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                logger.debug("warm shell hook runner did not start (%s); starting the hook directly", exc)
                return None
        if not worker.ready:
            try:
                ready = worker.reply(deadline, started=False)
            except (_Lost, ValueError):  # died, or wrote something that is not the ready line
                ready = None
            if ready != {"ready": 1}:
                _cold_until[key[::2]] = time.monotonic() + _COLD_SECONDS
                logger.warning("warm shell hook runner does not start with %s; its hooks start the usual way for %d s", argv[0], _COLD_SECONDS)
                worker.kill()
                return None
            worker.ready = True
        # Popen's text-mode stdin turns "\n" into os.linesep and encodes UTF-8 with errors="replace".
        stdin_bytes = stdin_json.replace("\n", os.linesep).encode("utf-8", "replace")
        worker.send({"argv": argv, "env": env, "cwd": cwd, "stdin": base64.b64encode(stdin_bytes).decode()})
        if worker.reply(deadline, started=False) != {"started": 1}:  # setup failed: the script never ran
            worker.kill()
            return None
        reply = worker.reply(deadline, started=True)
    except TimeoutError:
        worker.kill()
        result.update(timed_out=True, elapsed_seconds=round(time.monotonic() - t0, 3))
        return result
    except _Lost as lost:
        worker.kill()
        if not lost.started:  # nothing of the hook ran: run it once the usual way
            return None
        result["error"] = "the warm hook runner exited while running the hook"
        return result
    except BaseException:
        if worker is not None:  # interrupted or a garbled reply: never leave a hook running unattended
            worker.kill()
        raise
    if reply.get("retire"):
        _cold_until[key] = time.monotonic() + _COLD_SECONDS
        worker.close()  # the worker exits on its own right after a retiring reply
    else:
        _give_back(key, worker)
    result.update(returncode=reply["rc"], stdout=_text(reply["out"]), stderr=_text(reply["err"]),
                  elapsed_seconds=round(time.monotonic() - t0, 3))
    return result
