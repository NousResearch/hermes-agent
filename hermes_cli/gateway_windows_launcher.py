"""Windowless Windows gateway launcher (stdlib-only, safe under ``pythonw -I``).

Runs as the GUI-subsystem parent for both the Scheduled Task and the Startup-folder
login item — via ``pythonw.exe -I`` on unpackaged installs and the per-package
``hermes-gateway.exe`` app execution alias on MSIX/Store installs. Spawns the
console ``python.exe`` (or packaged sibling ``hermes*.exe``) with
``CREATE_NO_WINDOW`` so the launcher itself owns no console (no logon
``CTRL_CLOSE_EVENT``) while the gateway owns a single hidden console inherited by
every console descendant (no per-child console flash, and valid stdio handles).

Stdlib only: ``pythonw -I`` does not add the script directory or ``PYTHONPATH`` to
``sys.path``, and an in-flight ``hermes update`` may swap the checkout while this
parent waits for the gateway to exit.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

LAUNCHER_SUFFIX = ".launcher.json"
DEFAULT_RESTART_DELAY_MS = 15_000
DEFAULT_UPDATE_POLL_MS = 2_000
UPDATE_WAIT_MS = 7200 * 1000

_CREATE_NO_WINDOW = 0x08000000
_APPEXECLINK_TAG = 0x8000001B
_RESTART_EXIT_CODE = 75
_FATAL_CONFIG_EXIT = 78
_LAUNCH, _WAIT, _STOP = 10, 11, 12
_WAIT_KNOWN = 1 << 20


def task_base_path(spec_path: str) -> str:
    lower = spec_path.lower()
    for suffix in (LAUNCHER_SUFFIX, ".decide.vbs", ".vbs", ".cmd"):
        if lower.endswith(suffix):
            return spec_path[: -len(suffix)]
    return spec_path


def _pid_file(hermes_home: str) -> str:
    return hermes_home.rstrip("\\/") + os.sep + "gateway.pid"


def _requires_present(path: str | None) -> bool:
    if not path:
        return True
    if os.name == "nt":
        try:
            info = os.lstat(path)
        except OSError:
            return False
        return getattr(info, "st_reparse_tag", 0) == _APPEXECLINK_TAG or os.path.isfile(path)
    return os.path.lexists(path)


def _load_spec(spec_path: str) -> dict | None:
    try:
        with open(spec_path, encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != 1:
        return None
    argv = data.get("argv")
    hermes_home = data.get("hermes_home")
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(part, str) for part in argv)
        or not isinstance(hermes_home, str)
        or not hermes_home
    ):
        return None
    return data


def _resolve_command(spec: dict, launcher_argv0: str) -> tuple[list[str], str | None]:
    argv = list(spec["argv"])
    packaged_venv = None
    # On MSIX, distlib passes the real bin\*.exe path inside WindowsApps as argv[0].
    # Launching the sibling console exe stays inside the active package version even
    # after a Store update or if the user disabled the separate hermes.exe alias.
    if spec.get("requires") and launcher_argv0.lower().endswith(".exe"):
        bin_dir = os.path.dirname(os.path.abspath(launcher_argv0))
        requested = os.path.basename(argv[0].replace("\\", os.sep))
        for name in (requested, "hermes.exe"):
            candidate = os.path.join(bin_dir, name)
            if os.path.isfile(candidate):
                argv = [candidate, *argv[1:]]
                venv_dir = os.path.normpath(os.path.join(bin_dir, "..", "venv"))
                if os.path.isdir(venv_dir):
                    packaged_venv = venv_dir
                break
    return argv, packaged_venv


def _build_env(spec: dict, packaged_venv: str | None) -> dict[str, str]:
    env = dict(os.environ)  # health: allow PS-P05 -- standalone -I stdlib launcher; overrides HERMES_HOME and env from spec
    raw_env = spec.get("env")
    if isinstance(raw_env, dict):
        for key, value in raw_env.items():
            if isinstance(key, str) and isinstance(value, str):
                env[key] = value
    if packaged_venv:
        env["VIRTUAL_ENV"] = packaged_venv
    pythonpath = spec.get("pythonpath")
    if isinstance(pythonpath, list):
        entries = [entry for entry in pythonpath if isinstance(entry, str) and entry]
        if entries:
            static_pp = os.pathsep.join(entries)
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{static_pp}{os.pathsep}{existing}" if existing else static_pp
    return env


def _spawn_hidden(argv: list[str], cwd: str | None, env: dict[str, str], *, timeout: float | None = None) -> int:
    work = cwd if isinstance(cwd, str) and cwd and os.path.isdir(cwd) else None
    flags = _CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        proc = subprocess.Popen(
            argv,
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=flags,
        )
    except OSError:
        return 1
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return 1


def _run_once(spec_path: str, launcher_argv0: str) -> int:
    if not os.path.isfile(spec_path):
        return 0
    spec = _load_spec(spec_path)
    if spec is None:
        return 1
    requires = spec.get("requires")
    if isinstance(requires, str) and not _requires_present(requires):
        return 0
    argv, packaged_venv = _resolve_command(spec, launcher_argv0)
    code = _spawn_hidden(argv, spec.get("working_dir"), _build_env(spec, packaged_venv))
    if code == _FATAL_CONFIG_EXIT:
        return 0
    if code == 1 and os.path.isfile(_pid_file(spec["hermes_home"])):
        return 0
    return code


def _read_generation(spec_path: str) -> str:
    gen_path = task_base_path(spec_path) + ".relaunch-generation"
    if os.path.isdir(gen_path):
        return "=?"
    try:
        with open(gen_path, "rb") as handle:
            raw = handle.read(64)
    except FileNotFoundError:
        return ""
    except OSError:
        return "=?"
    first = raw.decode("latin-1").replace("\r", "\n").split("\n", 1)[0]
    return "=" + first.replace('"', "?")


def _positive_ms(spec: dict | None, key: str, default: int) -> int:
    value = spec.get(key) if isinstance(spec, dict) else None
    return value if type(value) is int and 1 <= value <= 3_600_000 else default


def _ask_decision(spec_path: str, generation: str, phase: str, launcher_argv0: str) -> int:
    spec = _load_spec(spec_path)
    if spec is None:
        return 0
    requires = spec.get("requires")
    if isinstance(requires, str) and not _requires_present(requires):
        return 0
    argv, packaged_venv = _resolve_command(spec, launcher_argv0)
    if len(argv) < 2 or argv[-1] != "run":
        return 0
    decision_argv = [*argv[:-1], "relaunch-decision", spec_path, f"g{generation}", phase]
    return _spawn_hidden(decision_argv, spec.get("working_dir"), _build_env(spec, packaged_venv), timeout=60)


def _run_startup(spec_path: str, launcher_argv0: str) -> int:
    if not os.path.isfile(spec_path):
        return 0
    generation = _read_generation(spec_path)
    phase = "logon"
    code = 0
    waited_ms = 0
    retry = True
    while True:
        spec = _load_spec(spec_path)
        update_poll_ms = _positive_ms(spec, "update_poll_ms", DEFAULT_UPDATE_POLL_MS)
        restart_delay_ms = _positive_ms(spec, "restart_delay_ms", DEFAULT_RESTART_DELAY_MS)
        decision = _ask_decision(spec_path, generation, phase, launcher_argv0)
        if (decision == _WAIT or _WAIT_KNOWN <= decision < 0x4000_0000) and waited_ms < UPDATE_WAIT_MS:
            time.sleep(update_poll_ms / 1000.0)
            phase = f"wait:{decision - _WAIT_KNOWN}" if decision >= _WAIT_KNOWN else "wait:"
            waited_ms += update_poll_ms
        elif decision == _STOP or (decision != _LAUNCH and phase == "relaunch"):
            break
        else:
            if decision != _LAUNCH:
                retry = False
            code = _run_once(spec_path, launcher_argv0)
            if code != _RESTART_EXIT_CODE or not retry:
                break
            phase = "relaunch"
            time.sleep(restart_delay_ms / 1000.0)
    return code


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv if argv is None else argv)
    launcher_argv0 = raw[0] if raw else ""
    args = raw[1:]
    startup = False
    if args and args[0] == "--startup":
        startup = True
        args = args[1:]
    if len(args) != 1 or not args[0]:
        return 2
    return _run_startup(args[0], launcher_argv0) if startup else _run_once(args[0], launcher_argv0)


if __name__ == "__main__":
    raise SystemExit(main())
