"""Whether a gateway service definition's launcher can start, checked before the definition is written.

A store-Python install runs its service through ``<root>/.hermes/bin/hermes``, which boots PM's bare
interpreter and then ``pm.environments.activate_dependencies``. With no dependency environment
committed for that root, the launcher exits 1 ("no dependency environment is committed for this
install") and the supervisor's restart policy turns that into an endless restart loop while the
gateway never runs (#146481, #125375). The install key is the root's own path, so a hand-bootstrapped
checkout, a PM generation's staged workspace or a package-manager tree can all land here with nothing
committed. Every writer's last gate (``gateway_service_owner.refuse_service_write``) asks before it
publishes a launcher, and keeps the installed definition instead of writing one that cannot boot.
"""
from __future__ import annotations

from pathlib import Path

#: What ``installation_command`` names when a definition runs the store launcher (POSIX writers only).
STORE_LAUNCHER_SUFFIX = "/.hermes/bin/hermes"


def service_launcher_scope(*, system: bool = False, run_as_user: str | None = None):
    """``(code root, HERMES_HOME, owner)`` the service's launcher is published for.

    A system unit serves the target user: paths under the caller's home are remapped to that user's,
    and *owner* is their ``(uid, username)``; a user service keeps this process's root and home.
    """
    from hermes_cli import gateway as gw

    root, home, owner = gw.PROJECT_ROOT, gw.get_hermes_home(), None
    if system:
        username, _group, home_dir, uid = gw._system_service_identity(run_as_user)
        root = Path(gw._remap_path_for_user(str(root), home_dir))
        home = Path(gw._hermes_home_for_target_user(home_dir))
        owner = (uid, username)
    return root, home, owner


def launcher_activation_failure(root: Path) -> str | None:
    """Why a service launcher published for *root* would exit before Hermes runs, else ``None``.

    Mirrors ``installation_command`` (which command the definition runs) and
    ``activate_dependencies`` (what that command needs), under the service's HERMES_HOME.
    Read-only: no process is started.
    """
    from hermes_cli._launchers import publishes_service_launcher
    from pm.environments import (
        named_install_state_dir, own_install_state_dir, own_state_committed_venv, site_packages)

    # An externally owned interpreter (Nix, developer venv) or a macOS app's own launcher keeps its
    # own packages.
    if not publishes_service_launcher(root):
        return None
    try:
        # The definition never carries a caller's HERMES_INSTALL_STATE_DIR: read the state the
        # service's launcher will select from, not the folder this process was named.
        environment = own_state_committed_venv(root)
    except RuntimeError as exc:  # an unreadable or foreign record fails the launcher the same way
        if named_install_state_dir() is not None and isinstance(exc.__cause__, PermissionError):
            return None  # a sandboxed caller may not read installs/<key>; the service can
        return str(exc)  # a record that is not a readable file (a directory, bad JSON) fails it too
    if environment is None:
        return "no dependency environment is committed for this install"
    # activate_dependencies refuses a recorded generation without site-packages; only a sealed
    # payload's own environment (nothing recorded) may lack one and keep its interpreter's paths.
    selected = site_packages(environment)
    if not selected.is_dir() and (own_install_state_dir(root) / "facts.json").is_file():
        return f"dependency environment has no site-packages: {selected}"
    return None


def definition_launcher_failure(definition: str, *, system: bool = False,
                                run_as_user: str | None = None) -> tuple[Path, str] | None:
    """``(root, reason)`` when the store launcher *definition* runs could not start, else ``None``."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    if STORE_LAUNCHER_SUFFIX not in definition:
        return None  # an interpreter command or an app's own launcher: nothing PM must commit for it
    root, home, _owner = service_launcher_scope(system=system, run_as_user=run_as_user)
    # health: allow HX016 -- the read-only PM lookup binds only the home, exactly as _prepare_service_launcher does
    token = set_hermes_home_override(home)
    try:
        reason = launcher_activation_failure(root)
    finally:
        reset_hermes_home_override(token)
    return None if reason is None else (root, reason)


def refuse_unbootable_launcher_write(definition: str, kind: str, *, system: bool = False,
                                     run_as_user: str | None = None) -> bool:
    """Refuse (with guidance) to write *definition* when the store launcher it runs cannot start."""
    failure = definition_launcher_failure(definition, system=system, run_as_user=run_as_user)
    if failure is None:
        return False
    root, reason = failure
    print(f"✗ Not writing the gateway {kind}: its launcher {root / '.hermes' / 'bin' / 'hermes'} "
          f"would exit at start ({reason}).")
    print("  The installed service definition, if any, is left unchanged.")
    print("  Run `hermes pm repair` for this install, or rerun this command with the install's own "
          "`hermes` (the one your service already runs), then retry.")
    return True
