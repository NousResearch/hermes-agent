"""Warm runner for Python shell hooks: runs one ``script.py`` job after another in one process.

Started by ``agent.shell_hook_warm`` with the hook's own interpreter, so it must import only the
standard library. Each job gets what ``<python> script.py args`` would get as a new process: argv,
environment, working directory, ``sys.path[0]`` = the script's folder, stdin and captured
stdout/stderr (also as ``sys.__stdout__``/``sys.__stderr__``) with this interpreter's pipe encodings
and newline handling, and the exit code ``sys.exit`` or an uncaught exception would give. Modules a
job imports beyond the standard library are dropped afterwards, so the next job loads them fresh.

Protocol (JSON lines on the original stdin/stdout; byte fields are base64): ``{"ready": 1}`` once,
then per job ``{"argv", "env", "cwd", "stdin"}`` -> ``{"started": 1}`` -> ``{"rc", "out", "err",
"retire"}``. When setting up a job fails, the worker sends ``{"setup_failed": ...}`` instead of
``started`` and exits, so the caller starts that hook the usual way. ``retire`` says this worker
exits right after the reply: the job left a thread, an exit or logging handler, or a compiled
extension module (one that cannot be loaded twice) that would act on or break a later job.
"""

import base64
import contextlib
import gc
import io
import json
import os
import runpy
import sys
import traceback

# Bound at start: a hook that replaces these module attributes cannot break this runner.
_b64decode, _b64encode, _dumps, _loads = base64.b64decode, base64.b64encode, json.dumps, json.loads
_run_path, _chdir, _environ, _abspath, _dirname = runpy.run_path, os.chdir, os.environ, os.path.abspath, os.path.dirname
_exit = os._exit
_NEWLINE = None if sys.platform == "win32" else "\n"  # what CPython gives its own std streams
# Read at start: an interpreter without them (before 3.11) fails before "ready", so hooks start the usual way.
_SAFE_PATH = sys.flags.safe_path
_STDLIB = sys.stdlib_module_names
_EXTENSION_SUFFIXES = (".pyd", ".so")


class _Capture(io.BytesIO):
    """A job's output buffer that survives the script closing or dropping its stream."""

    _shut = False

    def close(self) -> None:  # reads as closed, as the script expects; the bytes stay readable for the reply
        self._shut = True

    @property
    def closed(self) -> bool:
        return self._shut

    def write(self, data) -> int:
        if self._shut:
            raise ValueError("I/O operation on closed file.")
        return super().write(data)


def _exit_code(exc: SystemExit, stderr) -> int:
    code = exc.code
    if code is None:
        return 0
    if isinstance(code, int):
        return code & 0xFFFFFFFF if sys.platform == "win32" else code & 0xFF
    if stderr is not None:  # a new process writes it to sys.stderr as it is at exit
        with contextlib.suppress(Exception):  # the script's own stream, in any state it left it
            print(code, file=stderr)
    return 1


def _print_uncaught(exc: BaseException, script: str, stderr) -> None:
    tb = exc.__traceback__
    while tb is not None and os.path.normcase(tb.tb_frame.f_code.co_filename) != os.path.normcase(script):
        tb = tb.tb_next  # drop this runner's and runpy's frames, as a new process would not show them
    if stderr is not None:
        with contextlib.suppress(Exception):  # the script's own stream, in any state it left it
            traceback.print_exception(type(exc), exc, tb or exc.__traceback__, file=stderr)


def _setup(job: dict, streams: dict) -> dict:
    """Everything a job needs before its script runs; raises when the job cannot be set up."""
    argv = job["argv"]
    stdin = _b64decode(job["stdin"])
    _environ.clear()
    _environ.update(job["env"])
    _chdir(job["cwd"])
    if "tempfile" in sys.modules:
        sys.modules["tempfile"].tempdir = None  # found again from this job's TMP/TEMP
    out_b, err_b = _Capture(), _Capture()
    return {
        "argv": argv, "script": _abspath(argv[1]), "out_b": out_b, "err_b": err_b,
        "stdin": io.TextIOWrapper(io.BytesIO(stdin), *streams["stdin"], newline=_NEWLINE),
        "stdout": io.TextIOWrapper(out_b, *streams["stdout"], newline=_NEWLINE),
        "stderr": io.TextIOWrapper(err_b, *streams["stderr"], newline=_NEWLINE),
    }


def _run(job: dict) -> tuple:
    """``(rc, out, err, loaded_extension)`` for a job ``_setup`` prepared."""
    script = job["script"]
    saved_path, saved_modules = list(sys.path), set(sys.modules)
    saved_io = sys.argv, sys.stdin, sys.stdout, sys.stderr, sys.__stdin__, sys.__stdout__, sys.__stderr__
    if not _SAFE_PATH:  # safe_path: neither a hook child nor this runner put a script folder first
        sys.path[0] = _dirname(script)
    sys.argv = [job["argv"][1], *job["argv"][2:]]
    sys.stdin = sys.__stdin__ = job["stdin"]
    sys.stdout = sys.__stdout__ = job["stdout"]
    sys.stderr = sys.__stderr__ = job["stderr"]
    rc = 0
    try:
        _run_path(script, run_name="__main__")
    except SystemExit as exc:
        rc = _exit_code(exc, getattr(sys, "stderr", None))
    except BaseException as exc: # health: allow BLE001 -- the script's traceback goes to its captured stderr; a new process prints the traceback and exits 1
        _print_uncaught(exc, script, getattr(sys, "stderr", None))
        rc = 1
    finally:
        loaded_extension = False
        for collect in (True, False):  # again after the collect: a finalizer may import a module back
            for name in set(sys.modules) - saved_modules:
                if name.partition(".")[0] not in _STDLIB:
                    module = sys.modules.pop(name, None)
                    loaded_extension |= str(getattr(module, "__file__", "") or "").lower().endswith(_EXTENSION_SUFFIXES)
            module = None  # the collect must not find the last dropped module held here
            if collect:
                gc.collect()  # files, locks and finalizers the job left run now, as at a process's exit
        for stream in (getattr(sys, "stdout", None), getattr(sys, "stderr", None), job["stdout"], job["stderr"]):
            with contextlib.suppress(Exception):  # the script's own streams, in any state it left them
                stream.flush()
        sys.argv, sys.stdin, sys.stdout, sys.stderr, sys.__stdin__, sys.__stdout__, sys.__stderr__ = saved_io
        sys.path[:] = saved_path
    return rc, job["out_b"].getvalue(), job["err_b"].getvalue(), loaded_extension


def _log_handlers() -> int:
    logging = sys.modules.get("logging")
    return len(logging.getLogger().handlers) if logging else 0


def _dirty(log_handlers: int) -> bool:
    """True when the job left a thread or an exit or logging handler that would act during a later job."""
    import atexit
    threading = sys.modules.get("threading")
    return bool((threading and threading.active_count() > 1) or atexit._ncallbacks()
                or _log_handlers() != log_handlers)


def main() -> None:
    _dirty(_log_handlers())  # self-check: an interpreter that cannot run it fails before "ready"
    # Encodings a hook child started on pipes would get; this process was started the same way.
    streams = {name: (getattr(sys, name).encoding, getattr(sys, name).errors) for name in ("stdin", "stdout", "stderr")}
    proto_in = open(os.dup(0), "rb")
    proto_out = open(os.dup(1), "wb")
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):  # children a hook starts without capturing must not write into the protocol pipe
        os.dup2(null, fd)

    def send(obj: dict) -> None:
        proto_out.write(_dumps(obj).encode() + b"\n")
        proto_out.flush()

    send({"ready": 1})
    for line in proto_in:
        try:
            job = _setup(_loads(line), streams)
        except Exception as exc:  # health: allow BLE001 -- sent to the caller, which starts the hook the usual way
            send({"setup_failed": repr(exc)})
            return  # the environment may be half-replaced
        send({"started": 1})
        log_handlers = _log_handlers()
        rc, out, err, loaded_extension = _run(job)
        _chdir(_dirname(_abspath(__file__)))  # an idle worker must not keep the job's folder in use (Windows)
        retire = loaded_extension or _dirty(log_handlers)
        send({"rc": rc, "out": _b64encode(out).decode(), "err": _b64encode(err).decode(), "retire": retire})
        if retire:  # leave now: a thread the job left must not keep this process alive or act later
            _exit(0)


if __name__ == "__main__":
    main()
