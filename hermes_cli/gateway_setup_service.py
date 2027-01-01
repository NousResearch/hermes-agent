"""Gateway service setup orchestration; runtime startup is separate."""

import logging
import subprocess
import sys

from hermes_cli import gateway_service_owner

logger = logging.getLogger(__name__)

_PROBE_ERRORS = (OSError, subprocess.TimeoutExpired, RuntimeError)
_SYSTEMD_DISABLED_STATES = frozenset({
    "disabled", "masked", "masked-runtime", "static", "indirect", "not-found",
})

# Same words as the Desktop and Hermes-Setup switch (apps/desktop/src/i18n/en_gateway_autostart.ts).
SERVICE_INSTALL_QUESTION = (
    "Run Hermes in the background at login? Routines and phone connections work without opening Hermes."
)
SERVICE_LABEL = "Run Hermes in the background at login"
SERVICE_DESCRIPTION = "Routines and phone connections work without opening Hermes."
_NO_SERVICE_NOTE = ("Hermes won't run in the background: open Hermes after you log in to use routines and "
                    "phone connections. Turn it on anytime: hermes gateway install")


def record_service_choice(choice: str, config: dict | None = None) -> None:
    from hermes_cli.config import load_config, save_config

    if choice not in {"install", "decline"}:
        raise ValueError("service_install_choice must be install or decline")
    if user := gateway_service_owner.adopted_foreign_service_account():
        # The active home is another account's system unit home: saving would rewrite its config.
        print(f"Gateway service choice not saved: this home belongs to {user}.")
        return
    current = load_config()
    current.setdefault("gateway", {})["service_install_choice"] = choice
    save_config(current)
    # Setup keeps a working config which it saves again after this step.
    if config is not None:
        config.setdefault("gateway", {})["service_install_choice"] = choice


def wants_service_install(*, interactive: bool, install: bool = False,
                          config: dict | None = None) -> bool:
    from hermes_cli.config import load_config
    from hermes_cli.gateway import prompt_yes_no

    if install:
        return True
    if not interactive or not sys.stdin.isatty():
        return False
    choice = (config if config is not None else load_config()).get("gateway", {}).get("service_install_choice")
    if choice is None:
        if prompt_yes_no(SERVICE_INSTALL_QUESTION, True):
            return True
        record_service_choice("decline", config)
    return choice == "install"


def _probe_login_enabled(gw, backend: str | None, *, system: bool | None = None,
                         warning: str) -> bool | None:
    """Confirm login-start state for CLI commands; probe failures warn once instead of crashing."""
    try:
        return service_enabled(backend, system=system)
    except _PROBE_ERRORS as exc:
        logger.debug("start-at-login probe failed", exc_info=True)
        gw.print_warning(f"{warning} ({exc})")
        return None


def with_service_choice(cmd_gateway):
    """``gateway install|uninstall`` with ``--decline``: install records the opt-out and installs
    nothing; uninstall records it once login start is off. ``uninstall --keep-running`` turns off
    login start only. Without either flag: ``cmd_gateway``."""
    @gateway_service_owner.service_operation()  # the choice recorded after the uninstall is part of it
    def run(args):
        from hermes_cli import gateway as gw
        from hermes_cli.config import is_managed, managed_error

        decline = getattr(args, "decline", False)
        if decline and args.gateway_command == "install":
            if is_managed():
                managed_error("configure gateway service")
                return
            record_service_choice("decline")
            backend = None if gw._service_mgmt_blocked() else gw._service_backend()
            still_on = (
                _probe_login_enabled(
                    gw, backend,
                    warning="Gateway service choice saved as declined, but could not confirm whether an existing login service is still enabled",
                )
                if backend is not None
                else False
            )
            if still_on is True:
                print(
                    "✓ Gateway service choice saved as declined; your existing login service stays on "
                    "(turn it off with: hermes gateway uninstall --keep-running)."
                )
            elif still_on is False:
                print("✓ Gateway service declined. Install it any time: hermes gateway install")
            return
        keep_running = args.gateway_command == "uninstall" and getattr(args, "keep_running", False)
        target_system: bool | None = None
        if keep_running:
            if is_managed():
                managed_error("uninstall gateway service")
                return
            disable_login_service(args)
        else:
            if decline and args.gateway_command == "uninstall" and not is_managed():
                backend = None if gw._service_mgmt_blocked() else gw._service_backend()
                if backend == "systemd":
                    target_system = gw._select_systemd_scope(getattr(args, "system", False))
                elif backend == "runit":
                    target_system = gw._gw_runit().select_runit_scope(getattr(args, "system", False))
            cmd_gateway(args)
        if decline and not is_managed():
            # Never record an opt-out the host does not honour (e.g. a task Windows kept).
            # --keep-running already verified the targeted scope inside disable_login_service.
            if args.gateway_command == "uninstall" and not keep_running:
                backend = None if gw._service_mgmt_blocked() else gw._service_backend()
                still_on = _probe_login_enabled(
                    gw, backend, system=target_system,
                    warning="Could not confirm start-at-login state after uninstall",
                )
                if still_on is True:
                    gw.print_error("Start at login is still on; the gateway service choice was not saved.")
                    raise SystemExit(1)
            record_service_choice("decline")
    return run


def _disable_systemd_login(gw, args, warning: str) -> bool | None:
    system = gw._systemd_scope_preamble("uninstall", getattr(args, "system", False), require_installed=False)
    if gw.get_systemd_unit_path(system=system).exists():
        if not gw._systemd_unit_belongs_to_current_home(system):
            raise SystemExit(1)
        gw._run_systemctl(["disable", gw.get_service_name()], system=system, check=False, timeout=30)
    return _probe_login_enabled(gw, "systemd", system=system, warning=warning)


def _disable_runit_login(gw, args, warning: str) -> bool | None:
    runit = gw._gw_runit()
    system = runit.select_runit_scope(getattr(args, "system", False))
    runit.uninstall(system=system, stop=False)
    return _probe_login_enabled(gw, "runit", system=system, warning=warning)


def _disable_launchd_login(gw, _args, warning: str) -> bool | None:
    gw.gateway_service_owner.refuse_foreign_launchd_plist("uninstall")
    gw.get_launchd_plist_path().unlink(missing_ok=True)
    return _probe_login_enabled(gw, "launchd", warning=warning)


def _disable_windows_login(gw, _args, warning: str) -> bool | None:
    if gw._gw_windows().uninstall() is False:
        return True
    return _probe_login_enabled(gw, "windows", warning=warning)


_LOGIN_DISABLERS = {
    "systemd": _disable_systemd_login,
    "runit": _disable_runit_login,
    "launchd": _disable_launchd_login,
    "windows": _disable_windows_login,
}


def disable_login_service(args) -> None:
    """``gateway uninstall --keep-running``: turn off login start; the live gateway keeps running.
    systemd disables the unit (no stop), runit writes a ``down`` marker (no stop), launchd drops
    the plist (no bootout), Windows removes the Scheduled Task and Startup launcher (neither stops
    the gateway). Exits 1 if login start stays on for the scope it targeted."""
    from hermes_cli import gateway as gw

    gw._refuse_from_inside_gateway("uninstall", "the gateway from modifying its own service")
    backend = None if gw._service_mgmt_blocked() else gw._service_backend()
    disabler = _LOGIN_DISABLERS.get(backend or "")
    still_on: bool | None = (
        disabler(gw, args, "Could not confirm start-at-login state after disabling")
        if disabler is not None
        else False
    )
    if still_on is True:
        gw.print_error("Could not turn off start at login; the gateway service is still enabled.")
        raise SystemExit(1)
    if still_on is False:
        print("✓ Start at login is off. A running gateway keeps running until it stops.")


def _systemd_unit_enabled(gw, system: bool) -> bool:
    if not gw.get_systemd_unit_path(system=system).exists():
        return False
    if gw.gateway_service_owner.foreign_systemd_unit_home(system) is not None:
        return False
    result = gw._run_systemctl(["is-enabled", gw.get_service_name()], system=system,
                               check=False, timeout=10, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
    if result.returncode == 0:
        return True
    state = next((ln.strip().lower() for ln in (result.stdout or "").splitlines() if ln.strip()), "")
    if state in _SYSTEMD_DISABLED_STATES:
        return False
    detail = (result.stderr or result.stdout or "").strip() or f"exit status {result.returncode}"
    raise RuntimeError(f"systemctl is-enabled failed: {detail}")


def _launchd_login_enabled(gw) -> bool:
    """The plist exists and ``launchctl print-disabled`` does not mark its label disabled. A probe
    that times out, fails, or cannot run raises: an unknown state is never reported as on or off."""
    import os

    if not gw.get_launchd_plist_path().exists():
        return False
    domain = f"gui/{os.getuid()}"  # windows-footgun: ok — launchd only, never reached on Windows
    result = subprocess.run(["launchctl", "print-disabled", domain], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=10, check=False)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip() or f"exit status {result.returncode}"
        raise RuntimeError(f"launchctl print-disabled failed: {detail}")
    label = f'"{gw.get_launchd_label()}"'
    line = next((ln for ln in (result.stdout or "").splitlines() if label in ln), "")
    return not ("=> disabled" in line or "=> true" in line)


def service_enabled(backend: str | None, *, system: bool | None = None) -> bool:
    """Login start is actually on: an enabled systemd unit (either scope, or only the given
    ``system`` scope), a launchd plist whose label is not ``launchctl disable``d, or a Windows
    Scheduled Task / Startup launcher. An installed but disabled unit is False; a probe that fails
    (timeout, OSError, unexpected nonzero exit) raises."""
    from hermes_cli import gateway as gw

    if backend == "systemd":
        scopes = (False, True) if system is None else (bool(system),)
        return any(_systemd_unit_enabled(gw, scope) for scope in scopes)
    if backend == "runit":
        runit = gw._gw_runit()
        scopes = (False, True) if system is None else (bool(system),)
        return any(runit.is_start_on_boot_enabled(system=scope) for scope in scopes)
    if backend == "launchd":
        return _launchd_login_enabled(gw)
    if backend == "windows":
        return bool(gw._gw_windows().is_installed())
    return False


def ensure_gateway_service(context: str = "setup", *, interactive: bool = False,
                           install: bool = False, config: dict | None = None) -> bool:
    """Start existing services; install only with explicit setup consent.

    Import and ordinary noninteractive callers cannot install, even with a saved
    install preference. False leaves foreground/unmanaged startup to the caller.
    """
    from hermes_cli import gateway as gw
    from hermes_constants import is_container

    if is_container():
        gw.print_info("Run hermes gateway run as the container main process; use a Docker restart policy for persistence.")
        return False
    supports_systemd = gw.supports_systemd_services()
    supports_runit = gw.supports_runit_services()
    if not (supports_systemd or supports_runit or gw.is_macos() or gw.is_windows()):
        gw.print_info("No supported service manager found. Run: hermes gateway run")
        return False
    try:
        if gw._is_service_running():
            return True
        if gw._served_profile_needs_no_service():
            return True
        if not gw._is_service_installed():
            if context == "import" or not wants_service_install(
                interactive=interactive, install=install, config=config
            ):
                gw.print_info("No service installed. Run: hermes gateway run")
                gw.print_info(_NO_SERVICE_NOTE)
                return False
            if supports_systemd and gw.has_conflicting_systemd_units():
                gw.print_systemd_scope_conflict_warning()
                return False
            if supports_systemd:
                gw.systemd_install(force=False, non_interactive=True)
            elif supports_runit:
                gw._gw_runit().install(force=False, system=False, enable_on_startup=True)
            elif gw.is_macos():
                gw.launchd_install(force=False)
            else:
                # Setup's default-ON offer never springs a UAC prompt: non-admin falls back to Startup.
                gw._gw_windows().install(force=False, start_now=True, start_on_login=True, offer_elevation=False)
            # Installers can refuse without raising (e.g. temporary-home guard).
            if not gw._is_service_installed():
                gw.print_warning("Gateway service install did not complete. Retry: hermes gateway install")
                return False
            record_service_choice("install", config)
        if supports_systemd:
            gw.systemd_start()
        elif supports_runit:
            gw._gw_runit().start()
        elif gw.is_macos():
            gw.launchd_start()
        else:
            gw._gw_windows().start()
        gw.print_success("Hermes is running in the background (routines and phone connections).")
        return True
    except gw.UserSystemdUnavailableError as exc:
        gw.print_warning("Could not reach user systemd to start the gateway service:")
        gw._print_indented(str(exc), gw.print_info)
    except gw.SystemScopeRequiresRootError as exc:
        gw.print_warning(f"Gateway service needs root for this scope: {exc}")
        gw._print_system_scope_remediation("start")
    except SystemExit:
        gw.print_warning("Gateway service install did not complete. Retry: hermes gateway install")
    except Exception as exc:
        # Setup/import boundary: a service-manager failure of any kind degrades to the printed
        # manual retry (False); it never aborts the setup wizard or a restore.
        logger.debug("gateway service setup failed", exc_info=True)
        gw.print_warning(f"Gateway service setup failed: {exc}")
        gw.print_info("You can retry manually: hermes gateway install")
    return False


def record_installed_choice(backend: str | None, args) -> None:
    """Record ``install`` after ``gateway install`` once a service is installed; with
    ``--start-on-login`` only when login start is actually on (an install left disabled records nothing)."""
    from hermes_cli import gateway as gw

    if backend is None or not gw._is_service_installed():
        return
    if getattr(args, "start_on_login", None) is True:
        system = bool(getattr(args, "system", False)) if backend in {"systemd", "runit"} else None
        enabled = _probe_login_enabled(
            gw, backend, system=system,
            warning="Could not confirm start-at-login state; gateway service choice was not recorded",
        )
        if enabled is not True:
            return
    record_service_choice("install")


def _expand_choice_from_dotenv(raw: dict) -> dict:
    """Resolve ``${VAR}`` in ``gateway.service_install_choice`` using ``os.environ`` then read-only ``.env``."""
    import os
    import re
    from hermes_cli.config import get_env_path

    gw_cfg = raw.get("gateway")
    if not isinstance(gw_cfg, dict):
        return raw
    val = gw_cfg.get("service_install_choice")
    if not isinstance(val, str) or "${" not in val:
        return raw
    env_path = get_env_path()
    try:
        from hermes_cli.env_loader import resolve_home_dotenv  # health: allow PLC0415 -- env_loader is heavy (60+ modules) and this module imports without it
        dotenv_map = resolve_home_dotenv(env_path.parent)
    except (ImportError, OSError):
        dotenv_map = {}
    expanded = re.sub(
        r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}",
        lambda m: os.environ.get(m.group(1), dotenv_map.get(m.group(1), m.group(0))),
        val,
    )
    if expanded == val:
        return raw
    return {**raw, "gateway": {**gw_cfg, "service_install_choice": expanded}}


def _recorded_choice():
    """Effective ``gateway.service_install_choice``: config.yaml, ``${VAR}`` expansion and the
    managed overlay, read without creating anything under HERMES_HOME (no dirs, no backups).
    Raises on unreadable or invalid config so callers never mistake a read error for ``None``."""
    from hermes_cli.config import expand_config_refs, get_config_path
    from hermes_cli.config_backend import config_exists, read_config_doc
    from hermes_cli.managed_scope import apply_managed_overlay

    path = get_config_path()
    raw = read_config_doc(path) if config_exists(path) else {}
    base = _expand_choice_from_dotenv(raw) if isinstance(raw, dict) else {}
    # Same order as load_config: user ${VAR} expansion first, then the managed overlay wins.
    data = apply_managed_overlay(expand_config_refs(base))
    gateway_cfg = data.get("gateway")
    return gateway_cfg.get("service_install_choice") if isinstance(gateway_cfg, dict) else None


def _requests_install_options(args) -> bool:
    """The user named how to install (``--system``, ``--no-start-now``, ...), not just whether."""
    return (any(getattr(args, k, None) is not None for k in ("start_now", "start_on_login"))
            or any(getattr(args, k, False) for k in ("system", "run_as_user", "force", "force_unit_path")))


def install_after_setup(args) -> bool:
    """``hermes gateway install --if-missing``, the installers' step after setup: setup's one
    consent question (default Yes), never a second install path. A recorded decline installs
    nothing; an unanswered question is asked once, with or without a connected platform; a container or a host without a service manager gets
    setup's guidance. True hands an install the user spelled out with options to the explicit
    install path, which honours them; a Yes whose install then fails exits 1 so the installer's
    gateway stage reports it."""
    from hermes_cli import gateway as gw
    from hermes_constants import is_container

    try:
        choice = _recorded_choice()
    except Exception as exc:
        logger.debug("service choice read failed during install --if-missing", exc_info=True)
        gw.print_warning(
            f"Could not read saved gateway service choice ({exc}); skipping automatic install"
        )
        return False
    if choice == "decline":
        gw.print_info("Gateway service skipped (declined in setup). Install it any time: hermes gateway install")
        return False
    if gw._is_service_installed():
        # --start-on-login re-enables a unit left installed but disabled (plain ``gateway install``
        # without --if-missing always overrides a saved decline).
        if getattr(args, "start_on_login", None):
            enabled = _probe_login_enabled(
                gw, gw._service_backend(),
                warning="Could not confirm start-at-login state; leaving the installed gateway service as-is",
            )
            if enabled is False:
                return True
            if enabled is None:
                return False
        print("✓ Gateway service already installed")
        return False
    if _requests_install_options(args):
        # An installer's explicit opt-in (``--start-on-login --no-start-now``) is best-effort: a
        # host that cannot run a login service gets guidance and exit 0, never a failed install.
        unavailable = service_unavailable_reason()
        if unavailable is not None:
            gw.print_info(f"Gateway service not installed ({unavailable}). Run in the foreground: hermes gateway run")
            return False
        return True
    if ensure_gateway_service(context="setup", interactive=True):
        return False
    # A Yes (now or saved) that did not end in a running service is a failure: the install or its
    # start failed. Only a No records "decline" on a host that can run a service.
    attempted = sys.stdin.isatty() and not is_container() and gw._service_backend() is not None
    if attempted and _recorded_choice() != "decline":
        raise SystemExit(1)
    return False


def service_unavailable_reason() -> str | None:
    """Why this host cannot install a login gateway service (contract ``reason``), or None."""
    from hermes_cli import gateway as gw
    from hermes_cli.config import is_managed
    from hermes_constants import is_container

    if is_container():
        return "container"
    if is_managed():
        return "managed"
    if gw._service_mgmt_blocked():
        return "termux"
    backend = gw._service_backend()
    if backend is None:
        return "unsupported"
    if backend == "windows":
        try:
            from hermes_cli.gateway_windows_store import (
                AliasUnavailable, _python, is_packaged_program, logon_program,
            )
            python = _python()
            if is_packaged_program(python):
                logon_program(python)
        except AliasUnavailable:
            return "alias_unavailable"
        except Exception:
            logger.debug("Store alias probe failed", exc_info=True)
    return None


def service_status() -> dict:
    """``hermes gateway service-status --json``: read-only; never starts or installs anything."""
    from hermes_cli import gateway as gw
    from hermes_cli.config import is_managed

    reason = service_unavailable_reason()
    backend = gw._service_backend()
    # Probe failures (a timed-out systemctl, a missing launchctl) propagate: the CLI boundary turns
    # them into exit 1, so Desktop offers Retry instead of showing a false "Off".
    installed = backend is not None and gw._is_service_installed()
    enabled = installed and service_enabled(backend)
    choice = _recorded_choice()
    return {"available": reason is None, "backend": backend, "installed": bool(installed),
            "enabled": bool(enabled),
            "choice": choice if choice in ("install", "decline") else None,
            "managed": bool(is_managed()), "reason": reason}


def _cli_install_flag(gw, args, name: str, question: str, *, non_interactive: bool) -> bool:
    value = getattr(args, name, None)
    if value is not None:
        return value
    return gw.prompt_yes_no(question, True) if not non_interactive else True


def install_systemd_from_cli(args, *, force: bool, system: bool, run_as_user) -> None:
    from hermes_cli import gateway as gw

    if gw.is_wsl():
        gw.print_warning("WSL detected — systemd services may not survive WSL restarts.")
        gw._print_info_lines(
            "  Consider running in foreground instead: hermes gateway run",
            "  Or use tmux/screen for persistence: tmux new -s hermes 'hermes gateway run'",
        )
        print()
    non_interactive = not (hasattr(sys.stdin, "isatty") and sys.stdin.isatty())
    start_now = _cli_install_flag(
        gw, args, "start_now", "Start the gateway now after installing the service?",
        non_interactive=non_interactive,
    )
    start_on_login = _cli_install_flag(
        gw, args, "start_on_login", "Start the gateway automatically on login/boot with systemd?",
        non_interactive=non_interactive,
    )
    gw.systemd_install(
        force=force, system=system, run_as_user=run_as_user,
        enable_on_startup=start_on_login, non_interactive=non_interactive,
        force_unit_path=getattr(args, "force_unit_path", False),
    )
    if start_now:
        gw.systemd_start(system=system)


def _install_systemd_cli(gw, args, *, force: bool, system: bool, run_as_user) -> None:
    if gw.refuses_container_user_scope_install(system):
        raise SystemExit(1)
    gw._install_systemd_from_cli(args, force=force, system=system, run_as_user=run_as_user)


def _install_runit_cli(gw, args, *, force: bool, system: bool, run_as_user) -> None:
    non_interactive = not (hasattr(sys.stdin, "isatty") and sys.stdin.isatty())
    start_now = _cli_install_flag(
        gw, args, "start_now", "Start the gateway now after installing the service?",
        non_interactive=non_interactive,
    )
    start_on_login = _cli_install_flag(
        gw, args, "start_on_login", "Start the gateway automatically on boot/login with runit?",
        non_interactive=non_interactive,
    )
    runit = gw._gw_runit()
    runit.install(force=force, system=system, run_as_user=run_as_user, enable_on_startup=start_on_login)
    if start_now:
        runit.start(system=system)


def _install_launchd_cli(gw, args, *, force: bool, system: bool, run_as_user) -> None:
    gw.launchd_install(
        force,
        start_now=getattr(args, "start_now", None) is not False,
        force_unit_path=getattr(args, "force_unit_path", False),
        enable_on_startup=getattr(args, "start_on_login", None) is True,
    )


def _install_windows_cli(gw, args, *, force: bool, system: bool, run_as_user) -> None:
    gw._gw_windows().install(
        force=force,
        start_now=getattr(args, "start_now", None),
        start_on_login=getattr(args, "start_on_login", None),
        elevated_handoff=getattr(args, "elevated_handoff", False),
    )


_INSTALL_CLI_HANDLERS = {
    "systemd": _install_systemd_cli,
    "runit": _install_runit_cli,
    "launchd": _install_launchd_cli,
    "windows": _install_windows_cli,
}


def install_backend_from_cli(backend: str | None, args, *, force: bool, system: bool, run_as_user) -> None:
    """Dispatch ``hermes gateway install`` by backend via table lookup."""
    from hermes_cli import gateway as gw

    handler = _INSTALL_CLI_HANDLERS.get(backend or "")
    if handler is None:
        gw._handle_no_backend("install", wsl=True, s6=True)
        return
    handler(gw, args, force=force, system=system, run_as_user=run_as_user)


def _wizard_install_service(backend: str) -> None:
    """Choose persistence once; start-now without persistence stays unmanaged."""
    from hermes_cli import gateway as gw
    from hermes_cli.gateway_runtime import ensure_gateway_runtime

    if not sys.stdin.isatty():
        return
    start_now = gw.prompt_yes_no("  Start the gateway now?", True)
    if not wants_service_install(interactive=True):
        gw.print_info(_NO_SERVICE_NOTE)
        if start_now:
            result = ensure_gateway_runtime(gw.get_hermes_home(), timeout=5.0)
            if result.state == "ready":
                gw.print_success("Gateway runtime ready; no service was installed.")
            else:
                gw.print_info(f"Gateway runtime: {result.state} ({result.reason_code or 'pending'}). Check: hermes gateway status")
        else:
            gw.print_info("Run later: hermes gateway run. Install later: hermes gateway install")
        return
    try:
        scope, did_install = None, True
        if backend == "systemd":
            scope, did_install = gw.install_linux_gateway_from_setup(force=False, enable_on_startup=True)
        elif backend == "runit":
            gw._gw_runit().install(force=False, system=False, enable_on_startup=True)
        elif backend == "launchd":
            gw.launchd_install(force=False)
        else:
            gw._gw_windows().install(force=False, start_now=start_now, start_on_login=True)
        if not did_install or not gw._is_service_installed():
            gw.print_warning("Gateway service install did not complete. Retry: hermes gateway install")
            return
        record_service_choice("install")
        if start_now and backend != "windows":
            gw._setup_service_action("start", failed_label="Start failed", system=scope == "system")
    except (subprocess.CalledProcessError, SystemExit) as exc:
        gw.print_error(f"Install failed: {exc}")
        gw.print_info("You can try manually: hermes gateway install")
