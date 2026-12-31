"""Gateway FreeBSD rc.d backend: rcvar management via sysrc(8), lifecycle via service(8).

The rc.d script itself is shipped by the misc/hermes-agent port; the CLI only flips rcvars
and drives lifecycle. ``system=`` is accepted for API parity with the ``systemd_*`` helpers
but is a no-op — rc.d is inherently system-scoped.

The script runs ``hermes [-p <profile>] gateway run`` as ``hermes_gateway_user`` with that
account's HOME, so the service's HERMES_HOME is ``~user/.hermes`` or
``~user/.hermes/profiles/<profile>``. Like a systemd unit pinning HERMES_HOME, the rcvars belong
to that home: probes report "installed" only for it, and verbs refuse to operate it from another.

Extracted-backend conventions match ``hermes_cli/gateway_launchd.py``: bodies read facade
helpers through ``_gw()`` (late binding on ``hermes_cli.gateway``) so the seams tests and
callers patch on the facade keep intercepting the moved code.
"""
from __future__ import annotations

from pathlib import Path
import os
import shutil
import subprocess
import sys


def _gw():
    from hermes_cli import gateway  # late: the facade imports this module
    return gateway


FREEBSD_RC_SCRIPT_NAME = "hermes_gateway"
FREEBSD_RC_SCRIPT_PATH = Path("/usr/local/etc/rc.d") / FREEBSD_RC_SCRIPT_NAME
FREEBSD_RC_VAR = "hermes_gateway_enable"
FREEBSD_RC_USER_VAR = "hermes_gateway_user"
FREEBSD_RC_PROFILE_VAR = "hermes_gateway_profile"

# Privilege escalators, in preference order. sudo(8) is preferred so behavior matches the
# Linux path used elsewhere; doas(1) is the common lightweight FreeBSD alternative.
_FREEBSD_PRIV_ESCALATORS = ("sudo", "doas")


def is_freebsd() -> bool:
    return sys.platform.startswith("freebsd")


def _freebsd_is_root() -> bool:
    try:
        return os.geteuid() == 0
    except AttributeError:
        return False


def _freebsd_privilege_escalator() -> str | None:
    """Return the first available escalator command name, or None."""
    for name in _FREEBSD_PRIV_ESCALATORS:
        if shutil.which(name) is not None:
            return name
    return None


def freebsd_rc_present() -> bool:
    """FreeBSD with the port-installed rc.d script: enough to probe the service, which needs no
    root. A gateway the script started runs with service(8)'s PATH, where sudo/doas are absent."""
    return is_freebsd() and FREEBSD_RC_SCRIPT_PATH.exists()


def supports_freebsd_rc() -> bool:
    """True only on FreeBSD, with the port-installed rc.d script present AND a viable path
    to root (already root, or sudo/doas on PATH). Without one, callers cannot drive
    service(8) or sysrc(8), so the dispatcher falls through to the generic "not supported"
    branch and the user can still run `hermes gateway run` in the foreground."""
    if not freebsd_rc_present():
        return False
    if shutil.which("service") is None:
        return False
    return _freebsd_is_root() or _freebsd_privilege_escalator() is not None


def _freebsd_run_as_root(cmd: list[str], *, action: str) -> None:
    """Run *cmd* as root, directly or through the first available escalator.

    Failure raises ``CalledProcessError``, the error the lifecycle callers already handle for
    systemd. With no escalator, the command is printed for the user to run before raising."""
    argv = list(cmd)
    if not _freebsd_is_root():
        escalator = _freebsd_privilege_escalator()
        if escalator is None:
            print(f"  Run as root: {' '.join(cmd)}")
            raise subprocess.CalledProcessError(1, cmd)
        argv.insert(0, escalator)
    try:
        subprocess.run(argv, check=True)
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to {action} {FREEBSD_RC_SCRIPT_NAME}: exit {e.returncode}")
        raise


def _freebsd_probe(cmd: list[str]) -> subprocess.CompletedProcess:
    """Unprivileged read-only probe; never raises on a nonzero exit."""
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _rc_conf_get(var: str) -> str | None:
    """Value of *var* in rc.conf, or None when unset."""
    result = _freebsd_probe(["sysrc", "-n", "-i", var])
    return result.stdout.strip() if result.returncode == 0 else None


def freebsd_rc_enabled() -> bool:
    """rc.subr considers the service enabled (any rc.conf file, rc.conf.d included)."""
    if not FREEBSD_RC_SCRIPT_PATH.exists():
        return False
    return _freebsd_probe(["service", FREEBSD_RC_SCRIPT_NAME, "enabled"]).returncode == 0


def freebsd_rc_running() -> bool:
    """The rc.d supervisor's pidfile names a live process."""
    if not FREEBSD_RC_SCRIPT_PATH.exists():
        return False
    return _freebsd_probe(["service", FREEBSD_RC_SCRIPT_NAME, "status"]).returncode == 0


def _account_home_dir(user: str) -> str | None:
    import pwd  # local: the facade imports this module on Windows too
    try:
        return pwd.getpwnam(user).pw_dir
    except KeyError:
        return None


def freebsd_rc_service_home() -> Path | None:
    """HERMES_HOME the configured rc.d service runs, or None when no known account is set."""
    user = _rc_conf_get(FREEBSD_RC_USER_VAR)
    home_dir = _account_home_dir(user) if user else None
    if home_dir is None:
        return None
    root = Path(home_dir) / ".hermes"
    profile = _rc_conf_get(FREEBSD_RC_PROFILE_VAR)
    return root / "profiles" / profile if profile else root


def _caller_home_for(service_home_dir: str) -> Path:
    """This process's HERMES_HOME as it would run under *service_home_dir*. Only root remaps:
    root's default home (``sudo hermes ...``) is the operator acting for the service account, as
    for systemd system units; another user's home is never the account's."""
    gw = _gw()
    if _freebsd_is_root():
        return Path(gw._hermes_home_for_target_user(service_home_dir))
    return Path(gw.get_hermes_home())


def _same_home(a: Path, b: Path) -> bool:
    try:
        return a.expanduser().resolve() == b.expanduser().resolve()
    except (OSError, RuntimeError):
        return a == b


def _foreign_service_home() -> Path | None:
    """The configured service's HERMES_HOME when it is not this process's, else None."""
    service_home = freebsd_rc_service_home()
    if service_home is None:
        return None
    service_home_dir = _account_home_dir(_rc_conf_get(FREEBSD_RC_USER_VAR) or "")
    caller_home = _caller_home_for(service_home_dir or "")
    return None if _same_home(service_home, caller_home) else service_home


def freebsd_rc_installed() -> bool:
    """The service is enabled and runs THIS HERMES_HOME. Another home's service is not ours, so
    lifecycle verbs fall through to this home's own gateway instead of operating it."""
    return (freebsd_rc_present() and freebsd_rc_enabled() and freebsd_rc_service_home() is not None
            and _foreign_service_home() is None)


def _refuse_foreign_service(action: str) -> None:
    """Exit non-zero instead of operating another HERMES_HOME's rc.d service."""
    foreign = _foreign_service_home()
    if foreign is None:
        return
    print(f"✗ Refusing to {action} {FREEBSD_RC_SCRIPT_NAME}: it runs HERMES_HOME={foreign}, "
          f"but this process has HERMES_HOME={_gw().get_hermes_home()}.")
    print("  It belongs to another Hermes home. Run this from that home, or pass --force-unit-path")
    print("  to `hermes gateway install` to repoint the service at this one.")
    sys.exit(1)


def _service_identity(run_as_user: str | None) -> tuple[str, str, str] | None:
    """``(account, profile, HERMES_HOME)`` the rc.d service would run for this process, or None
    (with guidance printed) when the script cannot express it."""
    gw = _gw()
    try:
        # Refuses root unless named explicitly; under sudo it picks SUDO_USER.
        user, _group, home_dir, _uid = gw._system_service_identity(run_as_user)
    except ValueError as e:
        print(f"✗ {e}")
        return None
    target = _caller_home_for(home_dir)
    root = Path(home_dir) / ".hermes"
    try:
        parts = target.relative_to(root).parts
    except ValueError:
        parts = None
    if parts == ():
        return user, "", str(target)
    if parts is not None and len(parts) == 2 and parts[0] == "profiles":
        return user, parts[1], str(target)
    print(f"✗ The rc.d service runs {root} or one of its profiles as {user}; "
          f"this process has HERMES_HOME={target}.")
    print("  Run `hermes gateway run` in the foreground for a custom HERMES_HOME.")
    return None


def freebsd_rc_install(
    force: bool = False,
    system: bool = False,
    run_as_user: str | None = None,
    enable_on_startup: bool = True,
    non_interactive: bool = False,
) -> bool:
    """Enable hermes_gateway in rc.conf for this HERMES_HOME. Does NOT start: the dispatcher
    starts via freebsd_rc_start when the user opts in. *force* repoints a service that runs
    another home. rc.d has no installed-but-off state, so *enable_on_startup* is ignored.
    False (with guidance printed) when refused; sysrc failures raise."""
    del system, enable_on_startup, non_interactive  # dispatcher parity

    identity = _service_identity(run_as_user)
    if identity is None:
        return False
    user, profile, home = identity
    current = freebsd_rc_service_home() if freebsd_rc_enabled() else None
    if current is not None and not _same_home(current, Path(home)) and not force:
        print(f"✗ Refusing to repoint {FREEBSD_RC_SCRIPT_NAME}: it runs HERMES_HOME={current}, "
              f"but this process has HERMES_HOME={home}.")
        print("  Pass --force-unit-path to `hermes gateway install` to repoint it at this home.")
        return False

    print(f"Enabling {FREEBSD_RC_VAR}=YES in /etc/rc.conf (user {user}"
          f"{f', profile {profile}' if profile else ''})...")
    _freebsd_run_as_root(
        ["sysrc", f"{FREEBSD_RC_VAR}=YES", f"{FREEBSD_RC_USER_VAR}={user}",
         f"{FREEBSD_RC_PROFILE_VAR}={profile}"],
        action="enable",
    )
    return True


def freebsd_rc_uninstall(system: bool = False) -> bool:
    """Stop the gateway and remove its rcvars. Leaves the rc.d script in place (pkg-owned)."""
    del system
    if not freebsd_rc_enabled():
        print(f"✗ {FREEBSD_RC_SCRIPT_NAME} is not enabled in rc.conf")
        return False
    _refuse_foreign_service("uninstall")
    freebsd_rc_stop()
    print(f"Removing {FREEBSD_RC_VAR} from /etc/rc.conf...")
    # sysrc -x fails on an unset variable, so name only the ones present.
    present = [v for v in (FREEBSD_RC_VAR, FREEBSD_RC_USER_VAR, FREEBSD_RC_PROFILE_VAR)
               if _rc_conf_get(v) is not None]
    if present:
        _freebsd_run_as_root(["sysrc", "-x", *present], action="disable")
    print(f"  (The rc.d script {FREEBSD_RC_SCRIPT_PATH} is owned by the package")
    print("   manager — use 'pkg delete hermes-agent' to remove it.)")
    return True


def freebsd_rc_start(system: bool = False):
    del system
    _refuse_foreign_service("start")
    _freebsd_run_as_root(["service", FREEBSD_RC_SCRIPT_NAME, "start"], action="start")


def freebsd_rc_stop(system: bool = False):
    """Stop the service; already stopped is success (service(8) exits 1 for it, systemctl 0)."""
    del system
    _refuse_foreign_service("stop")
    if not freebsd_rc_running():
        print(f"{FREEBSD_RC_SCRIPT_NAME} is not running")
        return
    print(f"Stopping {FREEBSD_RC_SCRIPT_NAME}...")
    _freebsd_run_as_root(["service", FREEBSD_RC_SCRIPT_NAME, "stop"], action="stop")


def freebsd_rc_restart(system: bool = False):
    del system
    _refuse_foreign_service("restart")
    _freebsd_run_as_root(["service", FREEBSD_RC_SCRIPT_NAME, "restart"], action="restart")


def freebsd_rc_status(deep: bool = False, system: bool = False, full: bool = False):
    del deep, system, full
    result = subprocess.run(["service", FREEBSD_RC_SCRIPT_NAME, "status"], check=False)
    service_home = freebsd_rc_service_home()
    if service_home is not None:
        print(f"  HERMES_HOME: {service_home}")
    if result.returncode != 0:
        print()
        print("To start the gateway:")
        if _freebsd_is_root():
            print("  hermes gateway start")
        else:
            escalator = _freebsd_privilege_escalator() or "sudo"
            print(f"  {escalator} service {FREEBSD_RC_SCRIPT_NAME} start")
            print(f"  {escalator} sysrc {FREEBSD_RC_VAR}=YES   # start at boot")
