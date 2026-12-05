"""Gateway service setup orchestration; runtime startup is separate."""

import logging
import sys

logger = logging.getLogger(__name__)

SERVICE_INSTALL_QUESTION = (
    "Install the gateway service so Hermes starts automatically at login "
    "and keeps mobile, messaging, and routines connected?"
)
SERVICE_LABEL = "Keep Hermes running in the background"
SERVICE_DESCRIPTION = "Start at login so mobile, messaging, and routines stay connected."
_NO_SERVICE_NOTE = ("Without a service, mobile, messaging, and routines stop at logout/reboot; "
                    "routines cannot run while the host is off.")


def record_service_choice(choice: str, config: dict | None = None) -> None:
    from hermes_cli.config import load_config, save_config

    if choice not in {"install", "decline"}:
        raise ValueError("service_install_choice must be install or decline")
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


def with_service_choice(cmd_gateway):
    """``gateway install|uninstall`` with ``--decline``: install records the opt-out and installs
    nothing; uninstall records it once the service is gone. Without the flag: ``cmd_gateway``."""
    def run(args):
        from hermes_cli.config import is_managed, managed_error

        if getattr(args, "decline", False) and args.gateway_command == "install":
            if is_managed():
                managed_error("configure gateway service")
                return
            record_service_choice("decline")
            print("✓ Gateway service declined. Install it any time: hermes gateway install")
            return
        cmd_gateway(args)
        if getattr(args, "decline", False) and not is_managed():
            record_service_choice("decline")
    return run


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
    if not (supports_systemd or gw.is_macos() or gw.is_windows()):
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
        elif gw.is_macos():
            gw.launchd_start()
        else:
            gw._gw_windows().start()
        gw.print_success("Gateway service running (mobile, messaging, and routines).")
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


def _recorded_choice():
    """Read ``gateway.service_install_choice`` without touching the filesystem (no dir creation)."""
    from hermes_cli.config import get_config_path
    from hermes_cli.config_backend import config_exists, read_config_doc

    path = get_config_path()
    if not config_exists(path):
        return None
    try:
        data = read_config_doc(path)
    except Exception:
        logger.debug("service choice read failed", exc_info=True)
        return None
    if not isinstance(data, dict):
        return None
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

    if gw._is_service_installed():
        print("✓ Gateway service already installed")
        return False
    if _recorded_choice() == "decline":
        gw.print_info("Gateway service skipped (declined in setup). Install it any time: hermes gateway install")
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
    try:
        installed = backend is not None and gw._is_service_installed()
    except Exception:
        logger.debug("service install probe failed", exc_info=True)
        installed = False
    choice = _recorded_choice()
    return {"available": reason is None, "backend": backend, "installed": bool(installed),
            "choice": choice if choice in ("install", "decline") else None,
            "managed": bool(is_managed()), "reason": reason}


def _wizard_install_service(backend: str) -> None:
    """Choose persistence once; start-now without persistence stays unmanaged."""
    import subprocess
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
