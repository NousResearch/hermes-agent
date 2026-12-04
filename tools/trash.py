"""F3: trash-before-delete for file-tool deletes (ported idea from
fix-storage's trash with ``.trashinfo``, govijr/fix-storage @ c5911bb, MIT).

When enabled (default ON; config key ``trash_on_delete: false`` or env
``HERMES_TRASH_ON_DELETE=0`` disables), ``ShellFileOperations.delete_file``
moves the file into the trash dir instead of unlinking it, and writes a
freedesktop-style ``.trashinfo`` next to it recording the original path and
deletion date, so the delete is reversible.

Trash dir precedence: config ``trash_dir`` > env ``HERMES_TRASH_DIR`` >
``$HERMES_HOME/trash`` (default ``~/.hermes/trash``).

Layout: ``<trash_dir>/<UTCstamp>_<pid>/<basename>`` plus
``<basename>.trashinfo``. If the trash move fails, the delete FAILS (error)
rather than silently falling back to a hard delete.
"""

import json
import logging
import os

logger = logging.getLogger(__name__)

ENABLED_KEY = "trash_on_delete"
DIR_KEY = "trash_dir"
ENV_ENABLED = "HERMES_TRASH_ON_DELETE"
ENV_DIR = "HERMES_TRASH_DIR"

TRASH_MARKER = "TRASHED "

_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")


def _env_flag(var: str) -> bool | None:
    raw = os.environ.get(var)
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in _TRUTHY:
        return True
    if val in _FALSY:
        return False
    return None


def trash_enabled(config: dict | None) -> bool:
    """Default True; env var wins over the config dict."""
    env_val = _env_flag(ENV_ENABLED)
    if env_val is not None:
        return env_val
    if isinstance(config, dict):
        val = config.get(ENABLED_KEY)
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in _TRUTHY:
                return True
            if low in _FALSY:
                return False
    return True


def trash_root(config: dict | None) -> str:
    """Config ``trash_dir`` > env ``HERMES_TRASH_DIR`` > ``$HERMES_HOME/trash``."""
    if isinstance(config, dict):
        val = config.get(DIR_KEY)
        if isinstance(val, str) and val.strip():
            return os.path.expanduser(os.path.expandvars(val.strip()))
    env_dir = os.environ.get(ENV_DIR)
    if env_dir and env_dir.strip():
        return os.path.expanduser(os.path.expandvars(env_dir.strip()))
    home = os.environ.get("HERMES_HOME") or os.path.join(os.path.expanduser("~"), ".hermes")
    return os.path.join(home, "trash")


def build_trash_snippet(path: str, trash_dir: str) -> str:
    """Python snippet (run via the backend's ``python -c``) that moves *path*
    into *trash_dir* and writes a ``.trashinfo``. Directories are still refused
    with ``is a directory`` exactly like a hard delete. Prints
    ``TRASHED <dest>`` on success so the host can report the trash location.
    """
    return (
        "import shutil, pathlib, sys, os, datetime\n"
        f"p = pathlib.Path({json.dumps(path)})\n"
        f"trash_root = pathlib.Path({json.dumps(trash_dir)})\n"
        "if not p.exists() and not p.is_symlink():\n"
        "    sys.exit(0)\n"
        "if p.is_dir() and not p.is_symlink():\n"
        "    print('is a directory: ' + str(p), file=sys.stderr); sys.exit(2)\n"
        "stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + str(os.getpid())\n"
        "dest_dir = trash_root / stamp\n"
        "dest_dir.mkdir(parents=True, exist_ok=True)\n"
        "dest = dest_dir / p.name\n"
        "i = 1\n"
        "while dest.exists() or dest.is_symlink():\n"
        "    dest = dest_dir / (p.name + '.' + str(i)); i += 1\n"
        "shutil.move(str(p), str(dest))\n"
        "now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')\n"
        "info = dest_dir / (p.name + '.trashinfo')\n"
        "info.write_text('[Trash Info]\\nPath=' + str(p) + '\\nDeletionDate=' + now + '\\n', encoding='utf-8')\n"
        "print('TRASHED ' + str(dest))\n"
    )


def parse_trashed_path(stdout: str) -> str | None:
    """Extract the destination path from a trash snippet's stdout marker."""
    if not stdout:
        return None
    for line in stdout.splitlines():
        if line.startswith(TRASH_MARKER):
            return line[len(TRASH_MARKER):].strip()
    return None
