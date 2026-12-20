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

from dataclasses import dataclass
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
_MAX_TIMING_MS = 3_600_000
_REQUIRED_SPEC_KEYS = frozenset({"version", "hermes_home", "working_dir", "env", "pythonpath", "argv"})
_OPTIONAL_SPEC_KEYS = frozenset({"requires", "restart_delay_ms", "update_poll_ms"})


@dataclass(frozen=True)
class LauncherSpec:
    """Typed representation of a Windows ``<task>.launcher.json`` spec."""

    hermes_home: str
    working_dir: str
    env: tuple[tuple[str, str], ...]
    pythonpath: tuple[str, ...]
    argv: tuple[str, ...]
    requires: str | None = None
    restart_delay_ms: int | None = None
    update_poll_ms: int | None = None


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"the launcher spec contains unsupported JSON constant {token!r}")


def _clean_str(value: object, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ValueError(f"the launcher spec {label} must be a non-empty string")
    if "\r" in value or "\n" in value or "\x00" in value:
        raise ValueError(f"the launcher spec {label} contains a control character")
    return value


def _clean_str_tuple(value: object, label: str, *, allow_empty_list: bool) -> tuple[str, ...]:
    if not isinstance(value, list) or (not allow_empty_list and not value):
        raise ValueError(f"the launcher spec {label} must be a {'list' if allow_empty_list else 'non-empty list'}")
    return tuple(_clean_str(item, f"{label} item") for item in value)


def _clean_env_tuple(value: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, dict):
        raise ValueError("the launcher spec env must be an object")
    items: list[tuple[str, str]] = []
    for key, val in value.items():
        clean_key = _clean_str(key, "env key")
        clean_val = _clean_str(val, f"env.{clean_key}", allow_empty=True)
        items.append((clean_key, clean_val))
    return tuple(items)


def _clean_timing_ms(data: dict[str, object], key: str) -> int | None:
    if key not in data or data[key] is None:
        return None
    timing = data[key]
    if type(timing) is not int or not (1 <= timing <= _MAX_TIMING_MS):
        raise ValueError(f"the launcher spec {key} is out of range")
    return timing


def parse_launcher_spec(text: str) -> LauncherSpec:
    """Parse and validate the structural schema of a ``.launcher.json`` document.

    Ownership and security policy checks (allowed env keys, ``HERMES_HOME`` binding,
    MSIX alias ownership) live in ``gateway_runtime_service_identity.launcher_spec_identity``.
    """
    data = json.loads(text, parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise ValueError("the launcher spec must be a JSON object")
    keys = set(data)
    if not _REQUIRED_SPEC_KEYS <= keys or not keys <= (_REQUIRED_SPEC_KEYS | _OPTIONAL_SPEC_KEYS):
        raise ValueError("the launcher spec has missing or unexpected keys")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError(f"unsupported launcher spec version: {data['version']!r}")
    requires = None if data.get("requires") is None else _clean_str(data["requires"], "requires")
    return LauncherSpec(
        hermes_home=_clean_str(data["hermes_home"], "hermes_home"),
        working_dir=_clean_str(data["working_dir"], "working_dir"),
        env=_clean_env_tuple(data["env"]),
        pythonpath=_clean_str_tuple(data["pythonpath"], "pythonpath", allow_empty_list=True),
        argv=_clean_str_tuple(data["argv"], "argv", allow_empty_list=False),
        requires=requires,
        restart_delay_ms=_clean_timing_ms(data, "restart_delay_ms"),
        update_poll_ms=_clean_timing_ms(data, "update_poll_ms"),
    )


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


def _load_spec(spec_path: str) -> LauncherSpec | None:
    try:
        with open(spec_path, encoding="utf-8-sig") as handle:
            return parse_launcher_spec(handle.read())
    except (OSError, ValueError):
        return None


def _resolve_command(spec: LauncherSpec, launcher_argv0: str) -> tuple[list[str], str | None]:
    argv = list(spec.argv)
    packaged_venv = None
    # On MSIX, distlib passes the real bin\*.exe path inside WindowsApps as argv[0].
    # Launching the sibling console exe stays inside the active package version even
    # after a Store update or if the user disabled the separate hermes.exe alias.
    if spec.requires and launcher_argv0.lower().endswith(".exe"):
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


def _build_env(spec: LauncherSpec, packaged_venv: str | None) -> dict[str, str]:
    env = dict(os.environ)  # health: allow PS-P05 -- standalone -I stdlib launcher; overrides HERMES_HOME and env from spec
    for key, value in spec.env:
        env[key] = value
    if packaged_venv:
        env["VIRTUAL_ENV"] = packaged_venv
    if spec.pythonpath:
        static_pp = os.pathsep.join(spec.pythonpath)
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
    if not _requires_present(spec.requires):
        return 0
    argv, packaged_venv = _resolve_command(spec, launcher_argv0)
    code = _spawn_hidden(argv, spec.working_dir, _build_env(spec, packaged_venv))
    if code == _FATAL_CONFIG_EXIT:
        return 0
    if code == 1 and os.path.isfile(_pid_file(spec.hermes_home)):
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


def _ask_decision(spec_path: str, generation: str, phase: str, launcher_argv0: str) -> int:
    spec = _load_spec(spec_path)
    if spec is None:
        return 0
    if not _requires_present(spec.requires):
        return 0
    argv, packaged_venv = _resolve_command(spec, launcher_argv0)
    if len(argv) < 2 or argv[-1] != "run":
        return 0
    decision_argv = [*argv[:-1], "relaunch-decision", spec_path, f"g{generation}", phase]
    return _spawn_hidden(decision_argv, spec.working_dir, _build_env(spec, packaged_venv), timeout=60)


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
        update_poll_ms = spec.update_poll_ms if spec and spec.update_poll_ms is not None else DEFAULT_UPDATE_POLL_MS
        restart_delay_ms = (
            spec.restart_delay_ms if spec and spec.restart_delay_ms is not None else DEFAULT_RESTART_DELAY_MS
        )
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
