"""Source import-integrity checks for update and stash restoration."""

import json
import os
import subprocess
from pathlib import Path
from hermes_cli._launchers import runtime_command

# Modules imported on every startup. Unlike _UPDATE_CRITICAL_FILES (only parsed) these are
# *imported*, catching cross-module breakage (a name pulled from a sibling no longer exists).
_UPDATE_CRITICAL_MODULES = "hermes_cli.main", "run_agent", "model_tools", "toolsets"

#: Budget for the import probe. 120 s is not enough on a slow host: everything the
#: probe imports must first bootstrap, and on the armv8l chroot that reports it the
#: import of these four modules alone took longer than that, so a healthy install
#: was judged "unexecutable", its local changes rolled back, and its gateway left
#: stopped. 600 s (10 min) is a generous but finite bound, and
#: ``HERMES_UPDATE_IMPORT_TIMEOUT_S`` (or ``timeouts.update.import_probe``, which
#: wins) raises it for constrained hosts.
_PROBE_TIMEOUT_KEY = "update.import_probe"
_PROBE_TIMEOUT_ENV = "HERMES_UPDATE_IMPORT_TIMEOUT_S"


def _resolve_probe_timeout() -> float:
    """The probe budget, resolved the same way every other deadline in the app is."""
    from agent.deadline import resolve_timeout

    return resolve_timeout(_PROBE_TIMEOUT_KEY, default=600.0, env_var=_PROBE_TIMEOUT_ENV) or 600.0


def _probe_env(root: Path) -> dict[str, str]:
    """The probe's environment: inherited, but with setuid-style variables scrubbed.

    ``sudo`` clearenv drops ``PYTHON*``, ``LD_*`` and the rest except those the
    sudoers policy keeps; an inherited value would make the probe import a
    DIFFERENT tree than the checkout it is checking, so every failure it then
    reports is a bug in this environment, not in the update.
    """
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("PYTHON", "VIRTUAL_ENV", "LD_", "DYLD_")):
            env.pop(key, None)
    env.update({"HERMES_HOME": str(Path(root).resolve()), "HERMES_SKIP_UPDATE_CHECK": "1"})
    return env


def _critical_module_import_failures(
    root, *, report_runtime_errors: bool = False) -> dict[str, tuple[str, str]]:
    """Import each ``_UPDATE_CRITICAL_MODULES`` entry in a subprocess; return failures in probe order.

    Syntax validation only *parses*: a partially-updated tree (Windows ZIP copy loop) parses yet
    dies with ``ImportError: cannot import name``. The boot-selected subprocess
    keeps import side effects out of the updater's ``sys.modules``.
    Generic import-time exceptions are tolerated unless ``report_runtime_errors=True``.
    """
    from hermes_cli.update_cmd import _UPDATE_CRITICAL_MODULES
    from hermes_constants import FIRST_PARTY_MODULE_ROOTS
    import secrets
    marker = f"__HERMES_IMPORT_HEALTH_{secrets.token_hex(16)}__"
    probe = (
        "import importlib, json, sys\n"
        # Importing hermes_cli.main runs the startup dotenv load, which pulls external secret
        # sources (op/bws/command helpers, up to 120s each) unless argv says ``update``. The
        # probe only checks importability, so it inherits the updater's own argv contract.
        "sys.argv = ['hermes', 'update']\n"
        "failures = []\n"
        f"for name in {_UPDATE_CRITICAL_MODULES!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except ModuleNotFoundError as exc:\n"
        # A missing *third-party* module means deps aren't installed, not a skewed checkout;
        # only our own packages count. Roots come from hermes_constants so the user hint can't drift.
        "        missing = (getattr(exc, 'name', '') or '').split('.')[0]\n"
        f"        if missing in {tuple(sorted(FIRST_PARTY_MODULE_ROOTS))!r} or missing.startswith('hermes_') or {report_runtime_errors!r}:\n"
        "            failures.append((name, type(exc).__name__, str(exc)))\n"
        "    except ImportError as exc:\n"
        "        failures.append((name, type(exc).__name__, str(exc)))\n"
        "    except Exception as exc:\n"
        f"        if {report_runtime_errors!r}:\n"
        "            failures.append((name, type(exc).__name__, str(exc)))\n"
        "    except BaseException as exc:\n"
        "        failures.append((name, type(exc).__name__, str(exc)))\n"
        f"sys.stdout.write('\\n{marker}' + json.dumps(failures))\n")
    try:
        result = subprocess.run(
            runtime_command(Path(root), code=probe), cwd=str(root), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=_resolve_probe_timeout(), check=False,
            env=_probe_env(Path(root)))
    except subprocess.TimeoutExpired:
        return _probe_failure(
            "TimeoutExpired",
            f"timed out after {int(_resolve_probe_timeout())}s before reporting import health "
            f"(startup is slow on this host; raise {_PROBE_TIMEOUT_ENV} or "
            f"timeouts.{_PROBE_TIMEOUT_KEY} in config.yaml)")
    except (OSError, subprocess.SubprocessError):
        # Can't run the probe — don't block the update on our own tooling.
        return {}
    output = result.stdout or ""
    if marker not in output:
        return _probe_failure(
            "ProbeTerminated",
            f"terminated before reporting import health (exit code {result.returncode})")
    try:
        failures = json.loads(output.rsplit(marker, 1)[1])
        if not isinstance(failures, list) or any(
            not isinstance(item, list) or len(item) != 3 or not all(isinstance(v, str) for v in item)
            for item in failures):
            raise ValueError("invalid import-health payload")
        return {str(module): (str(kind), str(detail)) for module, kind, detail in failures}
    except (TypeError, ValueError):
        return _probe_failure("MalformedPayload", "reported malformed import health data")


def _probe_failure(kind: str, detail: str) -> dict[str, tuple[str, str]]:
    """Failure row for the probe itself (as opposed to a module it imported)."""
    return {"critical-module probe": (kind, detail)}


def _validate_critical_modules_import(
    root, *, report_runtime_errors: bool = False) -> tuple[bool, str | None, str | None]:
    """Return the first critical-module import failure, if any."""
    failures = _critical_module_import_failures(root, report_runtime_errors=report_runtime_errors)
    if failures:
        module = next(iter(failures))
        return False, module, failures[module][1]
    return True, None, None

