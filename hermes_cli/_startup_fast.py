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
    "is_global_fast_help_argv",
    "is_global_fast_version_argv",
    "normalize_hermes_home_env",
    "print_fast_version_info",
    "project_root_str",
    "read_install_method",
    "read_openai_version",
    "sticky_profile_may_override_home",
    "try_fast_config_get",
    "try_fast_help",
    "try_fast_skills_list",
    "try_fast_tools_list",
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


def is_global_fast_help_argv(argv: list[str]) -> bool:
    return argv in (["--help"], ["-h"])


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


def sticky_profile_may_override_home() -> bool:
    """True when a sticky ``active_profile`` may redirect ``HERMES_HOME`` on the slow path.

    Independent of ``container_mode_may_be_active()`` so ``HERMES_DEV=1`` and inside-container
    runs never bypass ``_apply_profile_override()`` for bare ``--help`` or ``--version``.
    """
    hermes_home = os.environ.get("HERMES_HOME", "").strip()
    if hermes_home:
        expanded = os.path.normpath(os.path.expanduser(hermes_home))
        if os.path.basename(os.path.dirname(expanded)) == "profiles":
            return False
        return active_profile_may_override_home(expanded)
    return active_profile_may_override_home(_default_home())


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


def _start_scoped_thread(target, *, name: str):
    """Run *target* on a short-lived daemon thread preserving active ContextVars."""
    import contextvars  # health: allow PLC0415 -- keep _startup_fast top-level stdlib surface minimal
    import threading  # health: allow PLC0415 -- keep _startup_fast top-level stdlib surface minimal

    ctx = contextvars.copy_context()
    thread = threading.Thread(target=ctx.run, args=(target,), name=name, daemon=True)  # health: allow HX012 -- ctx.run preserves caller profile scope without importing agent.*
    thread.start()
    return thread


def _format_update_status_line(status: dict, update_available_no_count: int, recommended_update_command) -> str | None:
    behind = status.get("behind")
    if status.get("rollback"):
        return (
            f"Newer than stable release v{status.get('sourceVersion')} — "
            f"'{recommended_update_command()}' moves back to it"
        )
    if behind == update_available_no_count:
        return f"Update available — run '{recommended_update_command()}'"
    if behind and behind > 0:
        commits_word = "commit" if behind == 1 else "commits"
        return f"Update available: {behind} {commits_word} behind — run '{recommended_update_command()}'"
    if behind == 0:
        return "Up to date"
    return None


_VERSION_FAST_PATCH_MODULES = (
    "hermes_cli.source_check",
    "hermes_cli.banner",
    "hermes_cli.config",
    "hermes_cli.update_channel",
)
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_GIT_OVERRIDE_ENV_KEYS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_SHALLOW_FILE",
    "GIT_NAMESPACE",
    "GIT_LITERAL_PATHSPECS",
    "GIT_GLOB_PATHSPECS",
    "GIT_NOGLOB_PATHSPECS",
    "GIT_ICASE_PATHSPECS",
)


def _is_full_hex_sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(ch in _HEX_CHARS for ch in value)


def _git_dir_exists_fast(root) -> bool:
    git_path = root / ".git"
    try:
        return git_path.is_dir() or git_path.read_text(encoding="utf-8-sig").strip().startswith("gitdir:")
    except OSError:
        return False


def _read_git_origin_fast(root_str: str) -> str:
    """Read ``remote.origin.url`` without importing ``source_check`` (avoids urllib/ssl)."""
    import subprocess  # health: allow PLC0415 -- keep _startup_fast top-level stdlib surface minimal

    env = dict(os.environ)  # health: allow PS-P05 -- read-only git remote.origin.url probe in checkout root, inherits PATH/git config only
    for key in _GIT_OVERRIDE_ENV_KEYS:
        env.pop(key, None)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        res = subprocess.run(
            ["git", "--no-optional-locks", "remote", "get-url", "origin"],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            cwd=root_str,
            env=env,
            check=False,
        )
        return (res.stdout or "").strip() if res.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _cached_source_status_fast(cache_file, identity: dict) -> dict | None:
    """Return a still-fresh, no-update-available cached status from ``source_check``'s own file."""
    import json  # health: allow PLC0415 -- keep _startup_fast top-level stdlib surface minimal
    import time  # health: allow PLC0415 -- keep _startup_fast top-level stdlib surface minimal

    try:
        cached = json.loads(cache_file.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not (
        isinstance(cached, dict)
        and cached.get("identity") == identity
        and isinstance(cached.get("status"), dict)
        and cached["status"].get("supported") is True
    ):
        return None
    status = cached["status"]
    # Any advertised update must go through full source_check so _hold_refused_release runs.
    if status.get("updateAvailable"):
        return None
    ttl = 3600 if status.get("error") else 24 * 3600
    ts = cached.get("ts")
    now = time.time()
    return status if isinstance(ts, (float, int)) and 0 <= now - ts < ttl else None


def _is_plain_git_source_install(root, home) -> bool:
    """True when ``detect_install_method(root)`` is guaranteed ``'git'`` with no overrides."""
    from pathlib import Path  # health: allow PLC0415 -- keep _startup_fast top-level stdlib surface minimal
    from hermes_constants import get_managed_system  # health: allow PLC0415 -- lightweight managed-mode probe
    from hermes_cli.steward import read_install_stamp  # health: allow PLC0415 -- already loaded by hermes_bootstrap; respects patches

    if read_install_stamp(root):
        return False
    if (root / ".install_method").exists() or (home / ".install_method").exists():
        return False
    if get_managed_system() is not None:
        return False
    nix_store = Path("/nix/store")
    if root == nix_store or nix_store in root.parents:
        return False
    return _git_dir_exists_fast(root)


def _try_fast_cached_version_info(*, check_updates: bool) -> bool:
    """Fast path for cold git-checkout ``hermes --version`` with a valid passive cache hit.

    Skips importing ``source_check`` (urllib/ssl), ``banner``, and 3,600-line ``hermes_cli.config``
    (which eagerly parses 21 platform ``plugin.yaml`` manifests) while reading the exact same
    ``config_strict_read`` + ``update_channel`` + ``source-checks/<id>.json`` authority.
    Falls back immediately if any patchable module is already imported or any condition is unsure.
    """
    if any(mod in sys.modules for mod in _VERSION_FAST_PATCH_MODULES):
        return False
    if os.environ.get("HERMES_REVISION") or (os.environ.get("HERMES_CONFIG_BACKEND") or "").strip():
        return False

    version_thread = None
    try:
        from hermes_cli import _subprocess_compat as _  # health: allow PLC0415 -- load before spawning thread so version_thread never stalls on import lock
        from hermes_cli.update_channel import (  # health: allow PLC0415 -- load before spawning thread to prevent import-lock contention with config_strict_read
            channel_config_path,
            channel_record,
            install_id,
            resolve_update_channel,
            rides_default_channel,
        )
        from hermes_cli.version_info import get_version_info as _get_version_info  # health: allow PLC0415 -- lazy import keeps _startup_fast stdlib-only

        def _warm() -> None:
            try:
                _get_version_info()
            except Exception:  # health: allow BLE001 S110 -- main thread checks result
                pass

        version_thread = _start_scoped_thread(_warm, name="fast-version-info")

        from pathlib import Path  # health: allow PLC0415 -- keep _startup_fast top-level stdlib surface minimal
        from hermes_constants import get_hermes_home  # health: allow PLC0415 -- lightweight home resolver
        from hermes_cli import __release_date__  # health: allow PLC0415 -- lightweight package metadata
        from hermes_cli.config_backend import user_config_ignored  # health: allow PLC0415 -- canonical config guard
        from hermes_cli.config_strict_read import require_readable_strict_config  # health: allow PLC0415 -- fail-closed config read without importing config.py

        root_str = project_root_str()
        root = Path(root_str).resolve()
        raw_home = Path(get_hermes_home())
        home = raw_home.resolve()
        if user_config_ignored() or not _is_plain_git_source_install(root, home):
            return False
        if home != channel_config_path(raw_home).parent.resolve():
            return False

        profile_config = require_readable_strict_config(home / "config.yaml")
        channel = resolve_update_channel(profile_config, root)
        if channel == "main":
            return False
        forward_only = rides_default_channel(channel_record(profile_config, root), channel, root)
        updates_disabled = (profile_config.get("updates") or {}).get("check") is False
        origin = _read_git_origin_fast(str(root)) if (check_updates and not updates_disabled) else ""
        openai_version = read_openai_version()

        version_thread.join()
        version_thread = None
        info = _get_version_info()
        commit = info.commit
        if info.source != "git" or not isinstance(commit, str) or not _is_full_hex_sha(commit):
            return False

        status: dict | None = None
        if check_updates and not updates_disabled:
            selected_branch = info.branch if info.branch and info.branch != "HEAD" else "main"
            identity = {
                "root": str(root),
                "home": str(home),
                "head": commit,
                "origin": origin,
                "branch": selected_branch,
                "channel": channel,
                "embedded": None,
                "branchOverride": False,
                "channelProtocol": 4,
                "forwardOnly": forward_only,
            }
            status = _cached_source_status_fast(home / "source-checks" / f"{install_id(root)}.json", identity)
            if status is None:
                return False

        print(f"Hermes Agent v{info.derived_version} ({__release_date__}) · {channel} · local {commit[:12]}")
        print(f"Install directory: {root_str}")
        print("Install method: git")
        print(f"Python: {sys.version.split()[0]}")
        print(f"OpenAI SDK: {openai_version}" if openai_version else "OpenAI SDK: Not installed")
        if status is not None:
            line = _format_update_status_line(status, -1, lambda: "hermes update")
            if line:
                print(line)
        return True
    except (Exception, SystemExit):  # health: allow BLE001 -- any edge case falls back to canonical slow path
        return False
    finally:
        if version_thread is not None:
            version_thread.join()


def print_fast_version_info(*, check_updates: bool = True) -> None:
    """THE canonical ``hermes --version`` output (also used by /version).

    Every lazy block degrades gracefully — a broken/heavy import can never take the basic version
    output down. Git version resolution and the passive update check overlap module imports and
    each other on joined worker threads so neither outlives this call.
    """
    if _try_fast_cached_version_info(check_updates=check_updates):
        return
    version_thread = None
    update_thread = None
    update_box: list[dict | None] = [None]
    update_no_count = -1
    recommended_cmd = None
    try:
        # Start git version resolution BEFORE importing banner/config so the ~95 ms git
        # rev-list runs in parallel with Python imports and config parsing.
        try:
            from hermes_cli.version_info import get_version_info as _get_version_info  # health: allow PLC0415 -- lazy import keeps _startup_fast stdlib-only

            def _warm_version_info() -> None:
                try:
                    _get_version_info()
                except Exception:  # health: allow BLE001 S110 -- main thread retries/falls back
                    pass

            version_thread = _start_scoped_thread(_warm_version_info, name="fast-version-info")
        except Exception:  # health: allow BLE001 S110 -- degraded env without version_info
            pass

        # Kick off check_for_updates(passive=True) right after importing source_check (before
        # importing banner or hermes_cli.config) so the update thread owns the GIL to import
        # config and parse config.yaml while git rev-list runs, then releases the GIL into
        # `git status` while the main thread finishes format_banner_version_label().
        if check_updates:
            try:
                from hermes_cli.config_backend import ConfigBackendUnavailable  # health: allow PLC0415 -- lazy import keeps _startup_fast stdlib-only
                from hermes_cli.source_check import (  # health: allow PLC0415 -- lazy import keeps _startup_fast stdlib-only
                    UPDATE_AVAILABLE_NO_COUNT,
                    check_for_updates,
                )

                update_no_count = UPDATE_AVAILABLE_NO_COUNT

                def _fetch_updates() -> None:
                    try:
                        update_box[0] = check_for_updates(passive=True)
                    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 S110 -- status is optional here (the outage is a SystemExit)
                        update_box[0] = None

                update_thread = _start_scoped_thread(_fetch_updates, name="fast-version-updates")
            except Exception:  # health: allow BLE001 S110 -- update check is optional
                pass

        format_banner_version_label = None
        try:
            from hermes_cli.banner import format_banner_version_label as _fmt_label  # health: allow PLC0415 -- lazy import keeps _startup_fast stdlib-only

            format_banner_version_label = _fmt_label
        except Exception:  # health: allow BLE001 S110 -- fallback prints version_info directly
            pass

        # Resolve lightweight fields first while the background threads run.
        root_str = project_root_str()
        openai_version = read_openai_version()

        try:
            if format_banner_version_label is None:
                raise RuntimeError("banner unavailable")
            version_line = format_banner_version_label()
        except Exception:  # health: allow BLE001 -- fallback keeps basic version working
            from hermes_cli import __release_date__  # health: allow PLC0415 -- lazy import keeps _startup_fast stdlib-only
            from hermes_cli.version_info import get_version_info  # health: allow PLC0415 -- lazy import keeps _startup_fast stdlib-only

            version_line = f"Hermes Agent v{get_version_info().derived_version} ({__release_date__})"

        install_method = None
        try:
            from pathlib import Path  # health: allow PLC0415 -- lazy import keeps _startup_fast stdlib-only
            from hermes_cli.config import (  # health: allow PLC0415 -- lazy import keeps _startup_fast stdlib-only
                detect_install_method as _detect_install_method,
                recommended_update_command as _recommended_update_command,
            )

            recommended_cmd = _recommended_update_command
            install_method = _detect_install_method(Path(root_str))
        except Exception:  # health: allow BLE001 -- fallback to cheap stamp probe
            install_method = read_install_method()

        print(version_line)
        print(f"Install directory: {root_str}")
        if install_method:
            print(f"Install method: {install_method}")
        print(f"Python: {sys.version.split()[0]}")
        print(f"OpenAI SDK: {openai_version}" if openai_version else "OpenAI SDK: Not installed")
    finally:
        if version_thread is not None:
            version_thread.join()
        if update_thread is not None:
            update_thread.join()

    if not check_updates or not update_box[0] or recommended_cmd is None:
        return
    try:
        line = _format_update_status_line(update_box[0], update_no_count, recommended_cmd)
        if line:
            print(line)
    except Exception:  # health: allow BLE001 S110 -- status is optional here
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
    if container_mode_may_be_active() or sticky_profile_may_override_home():
        return False

    print_fast_version_info()
    return True


def try_fast_help(argv: list[str] | None = None) -> bool:
    """Handle bare ``hermes --help`` / ``-h`` before the heavy import wall.

    Skips when container mode or a sticky non-default profile may apply so
    NixOS container routing and profile-scoped help paths keep using the
    authoritative slow path.
    """
    if argv is None:
        argv = sys.argv[1:]
    if not is_global_fast_help_argv(argv):
        return False
    if container_mode_may_be_active() or sticky_profile_may_override_home():
        return False

    from hermes_cli.main_subcommands import print_fast_help  # health: allow PLC0415 -- keep _startup_fast stdlib-only

    print_fast_help()
    return True


def try_fast_config_get(argv: list[str] | None = None) -> bool:
    """Handle unambiguous local ``hermes config get <key>`` before the heavy import wall."""
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) < 3 or argv[0] != "config" or argv[1] != "get":
        return False
    if container_mode_may_be_active():
        return False

    from hermes_cli.config_cmd_fast import try_fast_config_get as _try_fast_config_get  # health: allow PLC0415 -- keep _startup_fast stdlib-only

    return _try_fast_config_get(argv)


def try_fast_skills_list(argv: list[str] | None = None) -> bool:
    """Handle unambiguous local ``hermes skills list`` before the heavy import wall."""
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) < 2 or argv[0] != "skills" or argv[1] != "list":
        return False
    if container_mode_may_be_active():
        return False

    from hermes_cli.skills_cmd_fast import try_fast_skills_list as _try_fast_skills_list  # health: allow PLC0415 -- keep _startup_fast stdlib-only

    return _try_fast_skills_list(argv)


def try_fast_tools_list(argv: list[str] | None = None) -> bool:
    """Handle unambiguous local ``hermes tools list`` before the heavy import wall."""
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) < 2 or argv[0] != "tools" or argv[1] != "list":
        return False
    if container_mode_may_be_active():
        return False

    from hermes_cli.tools_cmd_fast import try_fast_tools_list as _try_fast_tools_list  # health: allow PLC0415 -- keep _startup_fast stdlib-only

    return _try_fast_tools_list(argv)
