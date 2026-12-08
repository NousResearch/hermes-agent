"""Cron pre-run script execution: timeouts, Windows venv bootstrap, process-tree termination,
and the claim-heartbeat thread that keeps a long script's run claim alive.

Split out of ``cron.scheduler``. Import names from this module directly (``cron.scheduler`` only
imports the few it calls itself). Origin-resident helpers and sibling split modules are reached
late-bound (``_sched`` / module refs at the bottom) so monkeypatching the defining module works.
"""

from __future__ import annotations

import codecs
import contextlib
import contextvars
import errno
import locale
import logging
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from cron import store_health
from cron.env_settings import cron_env_setting
from cron.jobs import _ensure_cron_dir, _job_output_dir
from cron.script_output import capture_script_output
from pathlib import Path
from typing import Any, Callable, Optional, TYPE_CHECKING

from hermes_cli._subprocess_compat import windows_hide_flags
from hermes_cli._startup_fast import project_root_str
from hermes_constants import SCRATCH_DIR_MARKER_ENV, SCRATCH_TMP_ENV_VARS, mkdir_under_hermes_home

if TYPE_CHECKING:
    from cron.cancellation import _CancelEventLike

# Log-record parity with the origin module.
logger = logging.getLogger("cron.scheduler")
_STDOUT_OVERFLOW_PREFIX = "Script execution failed: stdout exceeded "
_STORAGE_MARKERS = tuple(
    (code, f"[Errno {code}]", os.strerror(code).casefold()) for code in store_health.CAPACITY_ERRNOS
)
_STORAGE_OVERLAP = max(max(len(number), len(message)) for _, number, message in _STORAGE_MARKERS) - 1


def _positive_int(raw) -> Optional[int]:
    """``int(float(raw))`` when > 0, else None; raises on unparsable input."""
    timeout = int(float(raw))
    return timeout if timeout > 0 else None


def _timeout_from_env_or_config(
    env_var: str, config_key: str, parse: Callable[[Any], Any], label: str):
    """Shared env → ``cron.<config_key>`` resolution. ``parse`` returns the value or None to keep
    looking; a parse error on the env var WARNs, on config DEBUGs. None when neither yields."""
    env_value = cron_env_setting(env_var).strip()
    if env_value:
        try:
            value = parse(env_value)
            if value is not None:
                return value
        except Exception:
            logger.warning("Invalid %s=%r; using config/default", env_var, env_value)
    try:
        cfg = _sched.load_config() or {}
        cron_cfg = cfg.get("cron", {}) if isinstance(cfg, dict) else {}
        configured = cron_cfg.get(config_key)
        if configured is not None:
            value = parse(configured)
            if value is not None:
                return value
    except Exception as exc:
        logger.debug("Failed to load %s from config: %s", label, exc)
    return None


def _get_script_timeout() -> int:
    """Resolve cron pre-run script timeout from module/env/config with a safe default."""
    if _sched._SCRIPT_TIMEOUT != _sched._DEFAULT_SCRIPT_TIMEOUT:
        try:
            timeout = _positive_int(_sched._SCRIPT_TIMEOUT)
            if timeout is not None:
                return timeout
        except Exception:
            logger.warning(
                "Invalid patched _SCRIPT_TIMEOUT=%r; using env/config/default",
                _sched._SCRIPT_TIMEOUT)
    resolved = _timeout_from_env_or_config(
        "HERMES_CRON_SCRIPT_TIMEOUT", "script_timeout_seconds", _positive_int,
        "cron script timeout",
    )
    return _sched._DEFAULT_SCRIPT_TIMEOUT if resolved is None else resolved


_DEFAULT_MEDIA_SEND_TIMEOUT = 300


def _get_media_send_timeout() -> int:
    """Per-attachment media-send timeout: HERMES_CRON_MEDIA_SEND_TIMEOUT env, then
    ``cron.media_send_timeout_seconds``, then 300s (long TTS audio can exceed a 30s window)."""
    resolved = _timeout_from_env_or_config(
        "HERMES_CRON_MEDIA_SEND_TIMEOUT", "media_send_timeout_seconds", _positive_int,
        "cron media-send timeout")
    return _DEFAULT_MEDIA_SEND_TIMEOUT if resolved is None else resolved


def _media_scaled_timeout(base: float, media_files) -> float:
    """``base`` widened for the on-disk ``(path, is_voice)`` attachments the way the gateway's own
    upload deadline grows (``gateway.platforms.helpers.scaled_upload_deadline``): a platform answers
    an upload only once the file arrived, so a fixed cap reported a delivered file as failed."""
    from gateway.platforms.helpers import media_upload_seconds, scaled_upload_deadline
    return scaled_upload_deadline(base, media_upload_seconds(path for path, _voice in media_files or ()))


def _media_send_timeout_for(media_path) -> float:
    """``_get_media_send_timeout()`` for one attachment, widened by its upload time."""
    return _media_scaled_timeout(_get_media_send_timeout(), [(media_path, False)])


def _get_session_db_timeout() -> float:
    """Bound on run_job's SessionDB init: HERMES_CRON_SESSION_DB_TIMEOUT env, then
    ``cron.session_db_timeout_seconds`` (in DEFAULT_CONFIG), then 10s. Unlike sibling timeouts,
    0 is meaningful (unlimited, debugging opt-in), so values pass through untouched."""
    resolved = _timeout_from_env_or_config(
        "HERMES_CRON_SESSION_DB_TIMEOUT", "session_db_timeout_seconds", float,
        "cron.session_db_timeout_seconds")
    return 10.0 if resolved is None else resolved


def _read_windows_pyvenv_cfg(venv_dir: Path) -> dict[str, str]:
    try:
        lines = (venv_dir / "pyvenv.cfg").read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return {}
    return {
        key.strip().lower(): value.strip()
        for key, value in (raw.split("=", 1) for raw in lines if "=" in raw)
    }


# Mirrors ``python script.py``: sys.path[0] is the script's directory (none under -P), a real
# ``__main__`` module that outlives the body (atexit/threads can still pickle its classes; a
# runpy temp module is swapped out when the body returns), plus the live checkout next.
_POSIX_SCRIPT_BOOTSTRAP = """\
import importlib.machinery, os, sys, types
repo, script = sys.argv[1], sys.argv[2]
sys.argv = [script] + sys.argv[3:]
if sys.flags.safe_path:
    sys.path.insert(0, repo)
else:
    sys.path[0:1] = [os.path.dirname(script), repo]
main = types.ModuleType("__main__")
main.__file__ = script
main.__loader__ = importlib.machinery.SourceFileLoader("__main__", script)
main.__cached__ = None
main.__builtins__ = __builtins__
sys.modules["__main__"] = main
with open(script, "rb") as f:
    code = compile(f.read(), script, "exec")
exec(code, main.__dict__)
"""


def _posix_cron_script_argv(script: Path) -> tuple[list[str], dict[str, str]]:
    """POSIX managed-store installs run cron ``.py`` scripts on the selected dependency venv's
    interpreter: the store Python has the repo and managed site-packages only on its in-process
    ``sys.path``, so its children import neither (#123044). No ``PYTHONPATH``: everything the
    script spawns would inherit it and a foreign interpreter would load the store's compiled
    extensions (#123440). The venv resolves Hermes from its generation's workspace snapshot,
    rebuilt only on a dependency change, so the bootstrap puts the live checkout first.
    Lazy installs are off for the script's process tree: a script importing ``hermes_bootstrap``
    could otherwise complete a source update and ``execv`` itself onto the bare store Python."""
    from hermes_cli._launchers import resolve_store_python
    from pm.environments import project_python

    repo = Path(project_root_str())
    if resolve_store_python(repo) is None:
        return [sys.executable, str(script)], {}
    # project_python, not committed_venv as on Windows: a pre-PM venv selected before the first
    # commit runs on its OWN interpreter here, so there is no ABI mix (#122183).
    python = project_python(repo)
    if not python.is_file():
        # The caller's interpreter is the bare store Python here — the #123044 failure mode.
        raise RuntimeError(f"dependency environment interpreter is missing: {python}")
    return ([str(python), "-c", _POSIX_SCRIPT_BOOTSTRAP, str(repo), str(script)],
            {"HERMES_DISABLE_LAZY_INSTALLS": "1"})


def _windows_cron_python_invocation(python_exe: str) -> tuple[str, dict[str, str]]:
    """Hidden, output-capable Python invocation for Windows cron scripts. ``pythonw.exe`` loses
    captured output; uv venv launchers can re-exec the base console python and flash a window
    even with CREATE_NO_WINDOW, so run the base python directly with venv paths overlaid in env."""
    if sys.platform != "win32":
        return python_exe, {}

    interpreter = _sched.Path(python_exe)
    venv_dir = interpreter.parent.parent
    env_overlay: dict[str, str] = {}

    if interpreter.name.lower() == "pythonw.exe":
        sibling = interpreter.with_name("python.exe")
        if sibling.exists():
            interpreter = sibling

    from hermes_cli._launchers import resolve_store_python
    from pm.environments import committed_venv, site_packages as dependency_site

    repo = Path(project_root_str())
    managed_python = resolve_store_python(repo)
    if managed_python is not None:
        # Only the committed generation may overlay the store Python: ``selected_venv``
        # falls back to the leftover pre-PM <root>/venv, a foreign ABI (#122183). With
        # nothing committed, fall through so the handed venv keeps its own interpreter
        # and site-packages (a bare store Python would die on its first import).
        environment = committed_venv(repo)
        if environment is not None:
            return str(managed_python), {"PYTHONPATH": os.pathsep.join(
                [str(repo), str(dependency_site(environment))])}

    cfg = _read_windows_pyvenv_cfg(venv_dir)
    home = cfg.get("home", "")
    site_packages = venv_dir / "Lib" / "site-packages"
    if "uv" in cfg and home:
        base_python = _sched.Path(home) / "python.exe"
        if base_python.exists() and site_packages.exists():
            interpreter = base_python
            env_overlay["VIRTUAL_ENV"] = str(venv_dir)
            pythonpath_entries = [
                project_root_str(), str(site_packages)]
            existing_pythonpath = os.environ.get("PYTHONPATH", "")
            if existing_pythonpath:
                pythonpath_entries.append(existing_pythonpath)
            env_overlay["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

    return str(interpreter), env_overlay


def _terminate_cron_script_process(proc: subprocess.Popen) -> None:
    """Best-effort hard stop of a cron script and every child it spawned."""
    if proc.poll() is not None:
        return
    if sys.platform != "win32":
        _terminate_process_group(proc)
    else:
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=10,
                creationflags=windows_hide_flags(), check=False)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=1.0)


def _terminate_process_group(proc: subprocess.Popen) -> None:
    """POSIX: TERM the script's process group, then KILL if ANY member survived (a survivor holds
    the pipe write ends open and the caller's communicate() would block on EOF forever)."""
    try:
        process_group = os.getpgid(proc.pid)
        os.killpg(process_group, signal.SIGTERM)  # windows-footgun: ok — POSIX-only branch
    except (ProcessLookupError, PermissionError, OSError):
        return
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=1.0)
    try:
        os.killpg(process_group, 0)  # windows-footgun: ok — POSIX-only branch
    except (ProcessLookupError, OSError):
        return
    with contextlib.suppress((ProcessLookupError, PermissionError, OSError)):
        os.killpg(process_group, getattr(signal, "SIGKILL", signal.SIGTERM))


def _terminate_cron_script_tree(proc: subprocess.Popen) -> None:
    """Terminate a script tree, then fall back to the local process-group path."""
    if proc.poll() is not None:
        # Already reaped: kill_process_tree would log a spurious "no signal" warning.
        return
    def fallback(reason: str, *args, exc_info: bool = False) -> None:
        logger.warning(
            reason + "; falling back to process-group termination", *args, exc_info=exc_info)
        _terminate_cron_script_process(proc)

    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        return fallback("Cron script tree-kill received invalid pid %r", pid)
    try:
        # Function-local (monkeypatchable); separate try so an import problem is not
        # misreported as a kill failure.
        from agent.deadline import kill_process_tree
    except Exception:
        return fallback("agent.deadline.kill_process_tree unavailable", exc_info=True)
    try:
        if kill_process_tree(pid):
            return
    except Exception:
        return fallback("Cron script tree-kill failed for pid %s", pid, exc_info=True)
    fallback("Cron script tree-kill reported no signal for pid %s", pid)


def _windows_cron_bootstrap_argv(
    python_exe: str, env_overlay: dict[str, str], script_path: str) -> list[str]:
    """Bootstrap a cron script under the base interpreter with ``.pth`` support. Overlay mode puts
    the venv on ``PYTHONPATH``, but ``.pth`` files are only processed by ``site.addsitedir()``, so
    editable installs would be invisible; bootstrap via addsitedir + ``runpy.run_path`` (keeps
    ``__file__``/``sys.path[0]`` semantics). Plain invocation if the venv is unresolvable."""
    site_packages = next((Path(item) for item in env_overlay.get("PYTHONPATH", "").split(os.pathsep)
                          if Path(item).name == "site-packages"),
                         _sched.Path(env_overlay.get("VIRTUAL_ENV", "")) / "Lib" / "site-packages")
    if not site_packages.is_dir():
        # Warn: silent fallback would make "editable installs invisible" undiagnosable.
        logger.warning(
            "Windows cron script: venv site-packages %s not found; running "
            "without .pth processing (editable installs may be unimportable)",
            site_packages)
        return [python_exe, script_path]
    bootstrap = (
        "import os, runpy, site, sys;"
        f"site.addsitedir({str(site_packages)!r});"
        "script = sys.argv[1];"
        "sys.argv = [script] + sys.argv[2:];"
        "sys.path.insert(0, os.path.dirname(os.path.abspath(script)));"
        "runpy.run_path(script, run_name='__main__')"
    )
    return [python_exe, "-c", bootstrap, script_path]


def _resolve_script_path(script_path: str) -> tuple[Optional[Path], Optional[str]]:
    """Validate a job script path; ``(path, None)`` or ``(None, error)``. Scripts MUST resolve
    inside HERMES_HOME/scripts/ (relative, absolute and ``~`` paths are all validated — path
    traversal / absolute-path injection); contract of lifecycle_guard._expand_candidate_path."""
    scripts_dir = _sched._get_hermes_home() / "scripts"
    _ensure_cron_dir(scripts_dir)
    scripts_dir_resolved = scripts_dir.resolve()

    # Reject NUL eagerly: on Windows Path ops raise ValueError *after* expanduser so the try below
    # would not catch it. str() first so the guard itself cannot raise on a non-str script_path.
    # Same ingestion contract as cron.lifecycle_guard._expand_candidate_path: a NUL-bearing value can never
    # name a real script, and on Windows the Path operations raise ValueError *after* expanduser (expanduser
    # never expands "~user" there, so the try below never fires) — reject eagerly so both platforms fail
    # cleanly instead of crashing the scheduler. str() first so the guard itself can never raise TypeError
    # on a non-str script_path (e.g. a Path passed by a future caller) — the guard must be crash-proof even
    # though every current call site passes a plain str (#86832 review).
    if "\x00" in str(script_path):
        return None, f"Blocked: script path contains a NUL byte: {script_path!r}"
    try:
        raw = _sched.Path(script_path).expanduser()
    except (ValueError, RuntimeError, OSError):
        # RuntimeError: unexpandable ``~`` (no resolvable HOME).
        return None, f"Blocked: script path is not a valid filesystem path: {script_path!r}"
    path = raw.resolve() if raw.is_absolute() else (scripts_dir / raw).resolve()

    # Traversal / absolute-path / symlink escape guard — MUST stay inside HERMES_HOME/scripts/.
    try:
        path.relative_to(scripts_dir_resolved)
    except ValueError:
        return None, (
            f"Blocked: script path resolves outside the scripts directory "
            f"({scripts_dir_resolved}): {script_path!r}"
        )
    if not path.exists():
        # Scripts resolve against THIS profile's scripts/ dir by design (profiles never share files),
        # which is the usual reason a copied job cannot find a script that exists elsewhere (#94821).
        return None, (
            f"Script not found: {path}. Cron scripts are looked up only in this profile's folder "
            f"({scripts_dir_resolved}); if the job was copied from another profile, copy the script "
            f"there too, or edit the job with `hermes cron edit`."
        )
    if not path.is_file():
        return None, f"Script path is not a file: {path}"
    return path, None


def _resolve_cron_interpreter(interpreter: str) -> tuple[Optional[str], Optional[str]]:
    """``(python_exe, error)`` for a job's ``interpreter`` field. Checked at run time, not create
    time: a user venv can be rebuilt or moved while the job lives. Bare names are refused — they
    silently change meaning with PATH. The name (and the symlink target's name) must look like a
    Python: the lifecycle guard classifies ``.py`` scripts as Python and skips its shell reference
    walk, so ``interpreter=/bin/bash`` would run an unscanned ``.py`` body as shell. ``pythonw``
    is refused because it discards captured output (an agent job would go silently quiet)."""
    from cron.lifecycle_guard import _INTERPRETER_IMAGE_RE

    raw = interpreter.strip()
    try:
        resolved = Path(raw).expanduser()
        if not resolved.is_absolute():
            return None, (f"Interpreter must be an absolute or ~-prefixed path (got {raw!r}). "
                          "Bare names like 'python3' are not stable across PATH changes.")
        mode = resolved.stat().st_mode
        names = {resolved.name.lower(), resolved.resolve().name.lower()}
    except FileNotFoundError:
        return None, f"Interpreter not found: {raw}"
    except (RuntimeError, OSError) as exc:  # unknown ~user, unreadable parent, symlink loop
        return None, f"Unable to resolve interpreter path {raw!r}: {exc}"
    if not stat.S_ISREG(mode):
        return None, f"Interpreter path is not a file: {resolved}"
    if sys.platform != "win32" and not mode & 0o111:
        return None, f"Interpreter is not executable: {resolved}"
    if not all(_INTERPRETER_IMAGE_RE.match(name) and not name.startswith("pythonw")
               for name in names):
        return None, f"Interpreter must be a Python executable (python, python3, python3.12, ...): {resolved}"
    return str(resolved), None


def _script_argv(
    path: Path, interpreter: Optional[str] = None,
) -> tuple[Optional[list[str]], dict[str, str], Optional[str]]:
    """``(argv, env_overlay, error)`` for a validated script. Interpreter by extension — the
    shebang is deliberately NOT honoured (small, auditable surface): ``.sh``/``.bash`` → bash,
    else the job's ``interpreter`` when set, else a Python chosen by ``_posix_cron_script_argv``
    / ``_windows_cron_python_invocation``. Interpreter selection reads PM's install records and
    may raise; callers run this inside their ``try``."""
    if path.suffix.lower() in {".sh", ".bash"}:
        # which() finds Git Bash on Windows; None there → clear error instead of a "[WinError 2]".
        _bash = shutil.which("bash") or ("/bin/bash" if os.path.isfile("/bin/bash") else None)
        if _bash is None:
            return None, {}, (
                f"Cannot run .sh/.bash script {path.name!r}: bash not found on PATH. "
                "On Windows, install Git for Windows (which ships Git Bash) "
                "or rewrite the script as Python (.py)."
            )
        return [_bash, str(path)], {}, None
    if isinstance(interpreter, str) and interpreter.strip():
        # A user venv gets none of the managed-store overlays: the repo bootstrap / PYTHONPATH
        # exist to run Hermes' own dependency venv and would shadow the user's packages.
        python_exe, err = _resolve_cron_interpreter(interpreter)
        return ([python_exe, str(path)] if python_exe else None), {}, err
    if sys.platform != "win32":
        argv, env_overlay = _posix_cron_script_argv(path)
        return argv, env_overlay, None
    python_exe, env_overlay = _windows_cron_python_invocation(sys.executable)
    if env_overlay:
        return _windows_cron_bootstrap_argv(python_exe, env_overlay, str(path)), env_overlay, None
    return [python_exe, str(path)], env_overlay, None


def _managed_script_temp(env: dict[str, str]) -> Optional[tempfile.TemporaryDirectory]:
    scratch = env.get(SCRATCH_DIR_MARKER_ENV)
    if not scratch or any(env.get(key) not in (None, "", scratch) for key in SCRATCH_TMP_ENV_VARS):
        return None
    scratch_path = Path(scratch)
    store_health.check_write_capacity(scratch_path, "cron script scratch")
    if not scratch_path.is_dir():
        # Environment construction treats scratch creation as best-effort.
        mkdir_under_hermes_home(scratch_path)
    temporary = tempfile.TemporaryDirectory(dir=scratch, prefix="cron-script-", ignore_cleanup_errors=True)
    env.update(dict.fromkeys(SCRATCH_TMP_ENV_VARS, temporary.name))
    return temporary


def _script_storage_error(stderr: str) -> Optional[int]:
    folded = stderr.casefold()
    for code, number, message in _STORAGE_MARKERS:
        if number in stderr or message in folded:
            return code
    return None


def _script_result(
    captured, stdout: str, stderr: str, returncode: int, storage_error: int | None,
    output_limit: int, *, require_complete_output: bool, include_truncated_preview: bool,
) -> tuple[bool, str]:
    stdout_capture, stderr_capture = captured

    if returncode != 0:
        code = storage_error if stderr_capture.truncated else _script_storage_error(stderr)
        if code is not None:
            raise store_health.CronStorageExhausted("cron script", code, os.strerror(code))
        parts = [f"Script exited with code {returncode}"]
        if stderr:
            parts.append(f"stderr:\n{stderr}")
        if stdout:
            parts.append(f"stdout:\n{stdout}")
        return False, "\n".join(parts)
    if require_complete_output and stdout_capture.truncated:
        error = f"{_STDOUT_OVERFLOW_PREFIX}{output_limit} bytes and complete output is required."
        if include_truncated_preview:
            error = f"{error}\n\n{stdout}"
        return False, error
    return True, stdout


def _run_job_script(
    script_path: str, workdir: Optional[str] = None,
    cancel_event: Optional[_CancelEventLike] = None, interpreter: Optional[str] = None,
    *, require_complete_output: bool = False, include_truncated_preview: bool = False,
) -> tuple[bool, str]:
    """Execute a cron job's script and return ``(success, output)``; on failure *output* is the
    error message for the LLM to report. Env goes through ``build_subprocess_env`` (SECURITY.md
    §2.3). ``workdir`` sets the subprocess cwd only; the Python process cwd is NEVER mutated (an
    ``os.chdir()`` would leak into concurrent gateway sessions).

    Args: script_path: Path to the script. Relative paths are resolved against HERMES_HOME/scripts/.
    Absolute and ~-prefixed paths are also validated to ensure they stay within the scripts dir. workdir:
    Optional absolute path to use as the script's cwd. When set, the subprocess runs in this directory
    instead of the scripts-dir parent. See #69396. interpreter: the job's optional Python for
    ``.py`` scripts (#8714).
    """
    from tools.context import host_feature_refusal
    if refusal := host_feature_refusal("cron_scripts", "A cron script"):
        return False, refusal
    path, err = _resolve_script_path(script_path)
    if path is None:
        return False, err or "invalid script path"
    script_timeout = _get_script_timeout()
    temporary = None
    try:
        cron_config = (_sched.load_config() or {}).get("cron") or {}
        output_limit = cron_config.get("script_output_max_bytes", 256 * 1024)
        spool_limit = cron_config.get("script_output_spool_max_bytes", 0)
        if type(output_limit) is not int or not 1 <= output_limit <= 16 * 1024**2:
            return False, "Script execution failed: invalid cron.script_output_max_bytes"
        if type(spool_limit) is not int or not 0 <= spool_limit <= 1024**3:
            return False, "Script execution failed: invalid cron.script_output_spool_max_bytes"
        argv, env_overlay, err = _script_argv(path, interpreter)
        if argv is None:
            return False, err or "invalid script command"
        from terminal_backends.local import build_subprocess_env
        encoding = "utf-8" if sys.flags.utf8_mode else locale.getencoding()
        popen_kwargs: dict[str, Any] = {
            # detached-spawn: ok — awaited; cancel and timeout tree-kill the group
            "start_new_session": True,
        }
        if sys.platform == "win32":
            encoding = "utf-8"
            popen_kwargs = {
                "creationflags": windows_hide_flags()
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
        overlap = ""
        storage_error = None

        def observe_stderr(data: bytes) -> None:
            nonlocal overlap, storage_error
            # Catch storage errors in discarded text and across pipe reads.
            if storage_error != errno.ENOSPC:
                window = overlap + decoder.decode(data)
                storage_error = _script_storage_error(window) or storage_error
                overlap = window[-_STORAGE_OVERLAP:]

        # The process env is the LAUNCH profile's. For a job owned by a routed profile, drop that
        # profile's .env residue from the base first (no-op for the launch profile's own jobs), then
        # overlay the routed profile's own scope (which never enters os.environ under multiplex
        # semantics) before the sanitizer, which also overlays the names the owning profile declares
        # in terminal.env_passthrough from that scope (#114209). The factory snapshots the process
        # env itself — no raw copy at the spawn site (test_subprocess_env_guard).
        env = build_subprocess_env(strip_launch_profile=True)
        env.update(env_overlay)
        temporary = _managed_script_temp(env)
        # Subprocess cwd only (default: scripts-dir parent). NEVER os.chdir() the process.
        # Use the job's workdir as the subprocess cwd when configured, otherwise default to the scripts-dir
        # parent (back-compat). NEVER mutate the Python process cwd — that would leak into concurrent
        # gateway sessions (#69396).
        proc = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
            cwd=workdir or str(path.parent), env=env, **popen_kwargs)
        deadline = time.monotonic() + script_timeout
        cancelled = cancel_event.is_set if cancel_event is not None else lambda: False
        try:
            captured = capture_script_output(
                proc, output_limit, spool_limit, deadline, cancelled, _terminate_cron_script_tree,
                observe_stderr=observe_stderr,
            )
        except BaseException:
            _terminate_cron_script_tree(proc)
            raise
        finally:
            if proc.poll() is None:
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=1.0)
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=1.0)
        if captured is None:
            if cancelled():
                from cron.cancellation import cancel_reason
                return False, f"Script cancelled: {cancel_reason(cancel_event)}"
            return False, f"Script timed out after {script_timeout}s: {path}"

        stdout_capture, stderr_capture = captured
        stdout = stdout_capture.text(encoding).strip()
        stderr = stderr_capture.text(encoding).strip()

        # Redact secrets before ANY return path.
        try:
            from agent.redact import redact_sensitive_text
            stdout = redact_sensitive_text(stdout)
            stderr = redact_sensitive_text(stderr)
        except Exception as e:
            logger.warning("Failed to redact sensitive text from output: %s", e)
            stdout = stderr = "[REDACTED - redaction failed]"

        return _script_result(
            captured, stdout, stderr, proc.returncode, storage_error, output_limit,
            require_complete_output=require_complete_output,
            include_truncated_preview=include_truncated_preview,
        )
    except store_health.CronStorageExhausted:
        raise
    except Exception as exc:
        if isinstance(exc, OSError) and exc.errno in store_health.CAPACITY_ERRNOS:
            raise store_health.CronStorageExhausted("cron script", exc.errno, exc.strerror) from exc
        return False, f"Script execution failed: {exc}"
    finally:
        if temporary is not None:
            temporary.cleanup()


def _start_heartbeat_thread(loop_fn, name: str, fail_log) -> Optional[threading.Thread]:
    """Start ``loop_fn`` on a daemon thread inside a copy of the current context (multiplexed
    profile ContextVars). On failure calls ``fail_log(exc)`` and returns None."""
    thread = threading.Thread(
        target=contextvars.copy_context().run, args=(loop_fn,), name=name, daemon=True)
    try:
        thread.start()
    except Exception as exc:  # health: allow BLE001 -- RuntimeError or MemoryError: no heartbeat, so the caller must not run; fail_log logs the traceback
        fail_log(exc)
        return None
    return thread


def _run_job_script_with_claim_heartbeat(
    job: dict, script_path: str, workdir: Optional[str] = None,
    cancel_event: Optional[_CancelEventLike] = None,
) -> tuple[bool, str]:
    """Run a cron script while heartbeating its owned one-shot claim. A long script can outlive
    the stale-claim TTL; without a heartbeat another scheduler would re-dispatch the one-shot.
    Recurring/unclaimed runs have no durable claim → no thread. The owner is captured from the
    dispatched job, never re-read, so a stale runner cannot extend a replacement owner's claim."""
    if job_id := job.get("id"):
        store_health.check_write_capacity(_job_output_dir(job_id), "cron output")

    def run() -> tuple[bool, str]:
        return _run_job_script(script_path, workdir=workdir, cancel_event=cancel_event,
                               interpreter=job.get("interpreter"),
                               require_complete_output=True,
                               include_truncated_preview=bool(job.get("no_agent")))

    schedule = job.get("schedule")
    claim = job.get("run_claim")
    owner = str(claim.get("by") or "") if isinstance(claim, dict) else ""
    if not (isinstance(schedule, dict) and schedule.get("kind") == "once" and owner):
        return run()

    job_id = str(job.get("id") or "")
    stop = threading.Event()

    def _heartbeat_loop() -> None:
        while not stop.wait(_sched._RUN_CLAIM_HEARTBEAT_SECONDS):
            try:
                _sched.heartbeat_run_claim(job_id, expected_owner=owner)
            except Exception:
                logger.debug("Job '%s': script run_claim heartbeat failed", job_id, exc_info=True)

    heartbeat_thread = _start_heartbeat_thread(
        _heartbeat_loop, "cron-script-claim-heartbeat",
        lambda exc: logger.debug(
            "Job '%s': could not start script run_claim heartbeat", job_id, exc_info=exc),
    )
    if heartbeat_thread is None:
        return run()

    try:
        return run()
    finally:
        stop.set()
        # Bounded join: the heartbeat may be blocked on another process's jobs-file lock.
        heartbeat_thread.join(timeout=1.0)


# Late-bound origin namespace (see module docstring). Imported LAST so this module is fully
# populated before ``scheduler`` re-exports from it.
from cron import scheduler as _sched
