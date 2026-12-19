"""Pre-import startup fast paths — THE canonical lightweight helpers.

This module is imported by ``hermes_cli/main.py`` BEFORE its heavy import
wall (config, argparse tree, logging, providers). Everything here must stay
**stdlib-only and cheap** (os/sys file probes; no yaml, no hermes_cli.config,
no argparse). A guard test (``test_startup_fast_import_weight``) subprocess-
imports this module and fails if any heavy module sneaks into sys.modules.

Why this module exists (the bug class it kills): version-printing kept being
reimplemented as ``*_fast()`` copies at the top of main.py, each duplicating
canonical logic — project-root resolution, container detection, profile
detection. The copies drifted: eb4040242 changed the canonical output and
referenced ``PROJECT_ROOT`` inside the fast function, which doesn't exist
yet on the fast path → the fast path NameError'd on --version and nobody
noticed. One implementation, imported by both the fast path and the module
constants, makes that drift structurally impossible; the parity guard test
would have caught eb4040242 the day it landed.

``hermes_cli/main_container.py`` parses the same ``.container-mode`` file (and the module's root-owned
copy at :data:`ROOT_CONTAINER_MODE`); keep the file-format assumptions here and there in
sync (this module deliberately only PROBES existence/typos cheaply and errs
toward the slow path, which then does the authoritative parse).
"""

from __future__ import annotations

import os
import sys
import zipimport

__all__ = [
    "ROOT_CONTAINER_MODE",
    "active_profile_may_override_home",
    "container_mode_may_be_active",
    "ensure_project_root_on_path",
    "is_container_startup_environment",
    "is_desktop_ssh_backend_argv",
    "is_global_fast_version_argv",
    "live_profile_home",
    "normalize_hermes_home_env",
    "print_fast_version_info",
    "project_root_str",
    "read_install_method",
    "read_openai_version",
    "try_fast_version",
]


def _read_text(path: str) -> str | None:
    """Read a small text file, or None when it is missing/unreadable."""
    try:
        with open(path, encoding="utf-8-sig") as handle:
            return handle.read()
    except (OSError, UnicodeDecodeError):
        return None


def project_root_str() -> str:
    """Repo root as a str — the single source for main.py's PROJECT_ROOT.

    The root is the folder that holds ``hermes_agent/``: this package's parent today, one level higher
    once this package moves into ``hermes_agent/``. Stdlib only: it also runs from its file (-I -S).
    """
    parent = os.path.dirname(os.path.realpath(os.path.dirname(__file__)))
    for folder in (parent, os.path.dirname(parent)):
        if os.path.isdir(os.path.join(folder, "hermes_agent", "compat")):
            return folder
    return parent


def normalize_hermes_home_env() -> None:
    """Expand ``~``/``$VAR`` in ``HERMES_HOME`` once, at process entry, and write it back.

    fish does not expand ``~`` inside ``VAR=~/...`` and every shell passes a quoted value
    through verbatim, so a literal tilde reaches the process. ``Path("~/.hermes")`` is
    *relative*: the many raw ``os.environ["HERMES_HOME"]`` readers (this fast path, the
    active_profile probe, profile re-home, the dotenv loader) would each resolve it against
    cwd and scaffold a full home under ``<cwd>/~/.hermes``. One expansion here gives every
    reader the same absolute spelling; ``hermes_constants`` expands as well for non-CLI
    entry points. A relative value that is not tilde/variable-shaped is left alone.
    """
    raw = os.environ.get("HERMES_HOME", "")
    if not raw.strip():
        return
    expanded = os.path.expanduser(os.path.expandvars(raw.strip()))
    if expanded != raw:
        os.environ["HERMES_HOME"] = expanded


# ``hermes_cli.profiles._RESERVED_NAMES``, minus ``default`` (test_live_profile_home keeps them equal).
_RESERVED_PROFILE_NAMES = frozenset({"hermes", "test", "tmp", "root", "sudo"})


def live_profile_home(profile_name: str) -> str | None:
    """``hermes_cli.profiles.resolve_profile_env`` for ``default`` or a live profile, else None.

    Every ``-p``/``--profile``/sticky-profile start asks this first, so the usual answer does not
    import the profile manager. None (a missing, invalid or reserved name, an unreadable path) means
    ask the full resolver, which owns every error and its wording.
    """
    from pathlib import Path

    from hermes_constants import PROFILE_ID_RE, get_default_hermes_root, named_profile_is_live, profile_layout_root

    canon = profile_name.strip().lower()
    if canon in _RESERVED_PROFILE_NAMES or not PROFILE_ID_RE.match(canon):
        return None
    env_home = os.environ.get("HERMES_HOME", "").strip()
    try:
        # The exported spelling is kept: it may be a symlink or junction alias of the root (#82581).
        root = profile_layout_root(Path(env_home)) if env_home else get_default_hermes_root()
        home = root if canon == "default" else root / "profiles" / canon
        return str(home) if canon == "default" or named_profile_is_live(home) else None
    except (OSError, ValueError):
        return None


def _realpath_or_self(path: str) -> str:
    """``os.path.realpath`` that survives a deleted cwd.

    A relative ``sys.path`` entry is resolved through ``os.getcwd()``, which raises
    ``FileNotFoundError`` once the directory the process started in has been removed
    (a cron delivery child spawned from a reaped scratch workspace, #102941); the CLI
    then dies before it can parse argv.
    """
    try:
        return os.path.realpath(path)
    except OSError:
        return path


def ensure_project_root_on_path() -> None:
    """Put the project root at sys.path[0], deduping realpath-equivalents."""
    project_root = project_root_str()
    normalized_root = os.path.normcase(_realpath_or_self(project_root))
    sys.path[:] = [entry for entry in sys.path
                   if not entry or os.path.normcase(_realpath_or_self(entry)) != normalized_root]
    sys.path.insert(0, project_root)


def is_global_fast_version_argv(argv: list[str]) -> bool:
    return argv in (["--version"], ["-V"])


def is_desktop_ssh_backend_argv(argv: list[str]) -> bool:
    """Is ``argv`` the Desktop client's SSH backend spawn (``serve --ssh-session-token-file``)?

    That child has a fixed identity: Desktop names the remote profile explicitly (or none for
    the root home) and hands its session token through a 0600 FILE, never the
    ``HERMES_DASHBOARD_SESSION_TOKEN`` env var the local pool spawn uses. Every reader of
    "is this process Desktop's backend" needs both shapes; this is the argv half.
    """
    return "--ssh-session-token-file" in argv


def is_container_startup_environment() -> bool:
    """True when we're already INSIDE a container (fast path is then safe)."""
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return True
    cgroup = _read_text("/proc/1/cgroup") or ""
    return "docker" in cgroup or "podman" in cgroup or "/lxc/" in cgroup


def active_profile_may_override_home(hermes_root: str) -> bool:
    """Cheap probe: does an active non-default profile redirect HERMES_HOME?"""
    active = (_read_text(os.path.join(hermes_root, "active_profile")) or "").strip()
    return bool(active and active != "default")


def _default_home() -> str:
    return os.path.join(os.path.expanduser("~"), ".hermes")


def _resolved_home() -> str:
    return os.environ.get("HERMES_HOME", "").strip() or _default_home()


# The NixOS module's root-owned copy of the routing file (``environment.etc``), outside every container
# mount. For the module's home (its ``hermes_home=`` line) and that home's profiles it alone decides container
# routing; other homes still read their own ``.container-mode``. Here its presence only means "may route".
ROOT_CONTAINER_MODE = "/etc/hermes/container-mode"


def container_mode_may_be_active() -> bool:
    """Conservative probe for NixOS container-mode routing.

    False positives are fine (the slow path does the authoritative check). False negatives are NOT —
    they'd print the host's version instead of the container's — so any profile ambiguity means "may
    be active".
    """
    if os.environ.get("HERMES_DEV") == "1" or is_container_startup_environment():
        return False
    if os.path.lexists(ROOT_CONTAINER_MODE):
        return True
    hermes_home = os.environ.get("HERMES_HOME", "").strip()
    if hermes_home:
        if os.path.exists(os.path.join(hermes_home, ".container-mode")):
            return True
        parent_name = os.path.basename(os.path.dirname(os.path.normpath(hermes_home)))
        return parent_name != "profiles" and active_profile_may_override_home(hermes_home)
    default_home = _default_home()
    return active_profile_may_override_home(default_home) or os.path.exists(
        os.path.join(default_home, ".container-mode"))


def _parse_openai_version_text(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("__version__"):
            continue
        _key, _sep, value = stripped.partition("=")
        value = value.split("#", 1)[0].strip().strip("\"'")
        return value or None
    return None


def _read_openai_version_source(root: str) -> str | None:
    version_file = os.path.join(root, "openai", "_version.py")
    try:
        with open(version_file, encoding="utf-8-sig") as handle:
            return handle.read()
    except (OSError, UnicodeDecodeError):
        pass
    if not root or os.path.isdir(root):
        return None
    try:
        importer = zipimport.zipimporter(root)
        member = (
            os.path.join(importer.prefix, "openai", "_version.py")
            if importer.prefix
            else os.path.join("openai", "_version.py")
        )
        return importer.get_data(member).decode("utf-8-sig")
    except (OSError, zipimport.ZipImportError, UnicodeDecodeError):
        return None


def read_openai_version() -> str | None:
    """Read OpenAI SDK version without importing ``importlib.metadata``."""
    for base in sys.path:
        text = _read_openai_version_source(base or os.getcwd())
        if text is None:
            continue
        version = _parse_openai_version_text(text)
        if version is not None:
            return version
    return None


def read_install_method() -> str | None:
    """The installer's ``.install_method`` stamp, if present.

    Only the stamp (step 1 of ``config.detect_install_method``'s resolution order) — the
    managed/git/pip fallbacks need heavier imports and stay on the slow path.
    """
    method = _read_text(os.path.join(_resolved_home(), ".install_method"))
    return (method or "").strip().lower() or None


def print_fast_version_info(*, check_updates: bool = True) -> None:
    """THE canonical ``hermes --version`` output (also used by /version).

    Every lazy block degrades gracefully — a broken/heavy import can never take the basic version
    output down.
    """
    # Registry-owned banner label (includes "· upstream <sha>" for git installs); banner.py keeps
    # rich/prompt_toolkit lazy, so this import is light.
    try:
        from hermes_cli.banner import format_banner_version_label

        print(format_banner_version_label())
    except Exception:
        from hermes_cli.version_info import get_version_info, release_date_text

        print(f"Hermes Agent v{get_version_info().derived_version} ({release_date_text()})")
    print(f"Install directory: {project_root_str()}")
    # Authoritative resolver first (code-scoped stamp → managed → nix → git → pip; also self-heals
    # poisoned shared-home 'docker' stamps); cheap stdlib stamp probe only if it fails.
    try:
        from pathlib import Path

        from hermes_cli.config import detect_install_method

        install_method = detect_install_method(Path(project_root_str()))
    except Exception:
        install_method = read_install_method()
    if install_method:
        print(f"Install method: {install_method}")
    print(f"Python: {sys.version.split()[0]}")
    openai_version = read_openai_version()
    print(f"OpenAI SDK: {openai_version}" if openai_version else "OpenAI SDK: Not installed")
    if not check_updates:
        return
    # Synchronous update status — bounded by check_for_updates' own subprocess/network timeouts
    # and its 6-hour cache; any failure prints nothing.
    from hermes_cli.config_backend import ConfigBackendUnavailable

    try:
        from hermes_cli.source_check import UPDATE_AVAILABLE_NO_COUNT, check_for_updates
        from hermes_cli.config import recommended_update_command

        status = check_for_updates(passive=True)
        behind = status.get("behind")
        if status.get("rollback"):
            print(f"Newer than stable release v{status.get('sourceVersion')} — "
                  f"'{recommended_update_command()}' moves back to it")
        elif behind == UPDATE_AVAILABLE_NO_COUNT:
            print(f"Update available — run '{recommended_update_command()}'")
        elif behind and behind > 0:
            commits_word = "commit" if behind == 1 else "commits"
            print(f"Update available: {behind} {commits_word} behind — run '{recommended_update_command()}'")
        elif behind == 0:
            print("Up to date")
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 S110 -- status is optional here (the outage is a SystemExit)
        pass


def try_fast_version(argv: list[str] | None = None) -> bool:
    """Handle ``hermes --version`` before the heavy import wall.

    Only ``--version``/``-V`` (the ``version`` subcommand was removed —
    ``--version`` now carries the full output incl. update status), and
    never when container mode may need to route the command into the
    container.
    """
    if argv is None:
        argv = sys.argv[1:]
    if not is_global_fast_version_argv(argv):
        return False
    if container_mode_may_be_active():
        return False

    print_fast_version_info()
    return True


def _collect_then_freeze() -> None:
    """Collect real garbage while modules are intact, then freeze the rest so exit doesn't walk the heap."""
    import gc

    gc.collect()
    gc.freeze()


def freeze_startup_heap() -> None:
    """Freeze live startup objects once per CLI process and skip the redundant exit heap walk."""
    import atexit
    import gc

    atexit.unregister(_collect_then_freeze)
    atexit.register(_collect_then_freeze)
    if not gc.get_freeze_count():
        gc.freeze()
