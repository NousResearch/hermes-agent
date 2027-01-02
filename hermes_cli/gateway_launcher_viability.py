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

import re
from pathlib import Path

#: What ``installation_command`` names when a definition runs the store launcher (POSIX writers only).
STORE_LAUNCHER_SUFFIX = "/.hermes/bin/hermes"

#: A dependency-generation tree inside an install state folder (``installs/<key>/environments/<gen>``).
GENERATION_TREE_PATTERN = r"/installs/[^/\s\"'<>]+/environments/[^/\s\"'<>]+/+(?:workspace|venv)"


def service_launcher_scope(*, system: bool = False, run_as_user: str | None = None):
    """``(code root, HERMES_HOME, owner)`` the service's launcher is published for.

    A system unit serves the target user: paths under the caller's home are remapped to that user's,
    and *owner* is their ``(uid, username)``; a user service keeps this process's root and home.

    The root is resolved once, here: rendering (``generate_systemd_unit``, the launchd command
    builders), validation (``launcher_activation_failure``) and publication all bind to this one
    canonical install root, never to the generation workspace a venv console script ran from
    (#131164).
    """
    from hermes_cli import gateway as gw

    root, home, owner = service_root(gw.PROJECT_ROOT), gw.get_hermes_home(), None
    if system:
        username, _group, home_dir, uid = gw._system_service_identity(run_as_user)
        root = Path(gw._remap_path_for_user(str(root), home_dir))
        home = Path(gw._hermes_home_for_target_user(home_dir))
        owner = (uid, username)
    return root, home, owner


def service_root(root: Path) -> Path:
    """The install root a persisted supervisor command may name: the owning checkout.

    A generation's venv console script runs with PROJECT_ROOT inside
    ``installs/<key>/environments/<gen>/workspace`` — a GC-able tree keyed by its own path, with
    no committed dependency environment of its own, so a definition persisted from there
    crash-loops with "no dependency environment is committed" (#131164). Map such a root back to
    the checkout that owns the generation; every other root passes through unchanged.
    """
    from pm.environments import owning_install_root

    return owning_install_root(root) or Path(root)


def generation_tree_in_exec_lines(definition: str) -> str | None:
    """A dependency-generation tree named by an Exec directive, or ``None``.

    Matches ``installs/<key>/environments/<gen>/{workspace,venv}`` on Exec lines only: the PATH
    directive may legitimately carry a generation's bin dir for tooling, but no persisted launch
    command may.
    """
    for line in definition.splitlines():
        stripped = line.strip()
        if not stripped.startswith("Exec"):
            continue
        match = re.search(GENERATION_TREE_PATTERN + r"(?:/|$)", stripped)
        if match:
            return match.group(0)
    return None


def generation_launcher_in_plist(definition: str) -> str | None:
    """A launchd ProgramArguments entry launching from a generation tree, or ``None``.

    Tighter than the Exec-line scan: plists also serialize environment values, and a PATH may
    legitimately carry a generation's bin dir, so only the launcher binary itself —
    ``{workspace,venv}/(.hermes/)?bin/hermes`` — counts.
    """
    match = re.search(
        r"/installs/[^/\s\"'<>]+/environments/[^/\s\"'<>]+/+(?:workspace|venv)/+(?:\.hermes/)?bin/hermes\b",
        definition)
    return match.group(0) if match else None


def generation_tree_in_definition(definition: str) -> str | None:
    """A dependency-generation tree named anywhere in a definition, or ``None``.

    Returns the tree's absolute root (the prefix before ``/installs/`` included): ownership
    checks (``pm repair``'s heal) resolve this root back to the checkout that activated the
    generation before they may rewrite the file. Broader than the Exec-line scan on purpose.
    """
    match = re.search(r"[^\s\"'<>]*" + GENERATION_TREE_PATTERN, definition)
    return match.group(0) if match else None


def refuse_generation_launcher_write(definition: str, kind: str) -> bool:
    """Refuse (with guidance) when a service definition would launch from a dependency-generation
    tree. The tree's install key matches nothing recorded, so the supervised service crash-loops
    with "no dependency environment is committed" until the definition is regenerated from the
    stable install root (#131164)."""
    tree = generation_tree_in_exec_lines(definition) or generation_launcher_in_plist(definition)
    if tree is None:
        return False
    print(f"✗ Refusing to write the gateway {kind}: its launch commands point into a "
          f"dependency-generation tree ({tree.rstrip('/')}).")
    from hermes_cli import gateway as gw

    stable = service_root(gw.PROJECT_ROOT) / ".hermes" / "bin" / "hermes"
    print("  Generation workspaces are rebuilt and collected; supervisor commands must launch "
          "from the stable install root.")
    print(f"  Re-run the command from the stable launcher (for example: {stable} gateway install).")
    return True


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
