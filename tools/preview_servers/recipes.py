"""Launch recipes: commands discovered from project files, run only once the user approved them.

Discovery reads ``package.json`` scripts and ``Procfile`` web lines in the checkout and its direct
subfolders (a ``web/`` + ``api/`` stack); it never executes anything. Approval is a record in the
Hermes home keyed by repository, folder, command and OS, so every lane of a repository shares it
and nothing a repository ships can mark its own command approved.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from hermes_cli._subprocess_compat import harden_git_argv, noninteractive_git_env
from hermes_constants import get_hermes_home
from utils.files import atomic_json_write
from utils.git import run_git

_SCRIPT_NAMES = ("dev", "start", "serve", "preview")
_LOCKFILE_RUNNERS = (("pnpm-lock.yaml", "pnpm"), ("yarn.lock", "yarn"), ("bun.lockb", "bun"), ("bun.lock", "bun"))
_SKIP_DIRS = frozenset({"node_modules", "dist", "build", "vendor", "venv", ".venv"})
_MAX_SUBDIRS = 64
# Serializes the approval store's read-modify-write: two approvals at once must both be kept.
_store_lock = threading.Lock()


@dataclass(frozen=True)
class Recipe:
    """One launch command: ``cwd`` is relative to the checkout (``.`` = its root)."""

    id: str
    command: str
    cwd: str
    source: str


def repository_key(checkout: str) -> str:
    """The repository every lane of *checkout* shares (its common git dir), else the folder."""
    result = run_git(harden_git_argv(["rev-parse", "--path-format=absolute", "--git-common-dir"]), cwd=checkout,
                     env=noninteractive_git_env(), timeout=10)
    common = result.stdout.strip() if result.returncode == 0 else ""
    return os.path.realpath(common) if common else os.path.realpath(checkout)


def recipe_id(repo: str, cwd: str, command: str) -> str:
    return hashlib.sha256(json.dumps([repo, cwd, command, sys.platform]).encode("utf-8")).hexdigest()[:16]


def _package_runner(folder: Path) -> str:
    return next((runner for lock, runner in _LOCKFILE_RUNNERS if (folder / lock).is_file()), "npm")


def _port_args(runner: str, script: str) -> str:
    """Arguments binding a script to the lane's port when the tool it runs ignores ``$PORT``: a bare
    ``vite`` (dev or preview) with no port of its own. They are part of the command the user approves."""
    words = script.split()
    if not words or words[0] != "vite" or any(w.startswith(("--port", "--host")) for w in words):
        return ""
    return f"{' --' if runner == 'npm' else ''} --port $PORT --strictPort --host 127.0.0.1"


def _folder_commands(folder: Path) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    package = folder / "package.json"
    if package.is_file():
        try:
            scripts = json.loads(package.read_text(encoding="utf-8-sig")).get("scripts") or {}
        except (OSError, ValueError, AttributeError):
            scripts = {}
        runner = _package_runner(folder)
        found += [(f"{runner} run {name}{_port_args(runner, scripts[name])}", f"package.json scripts.{name}")
                  for name in _SCRIPT_NAMES if isinstance(scripts, dict) and isinstance(scripts.get(name), str)]
    procfile = folder / "Procfile"
    if procfile.is_file():
        for line in procfile.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            kind, _, command = line.partition(":")
            if kind.strip() == "web" and command.strip():
                found.append((command.strip(), "Procfile web"))
    return found


def _candidate_folders(root: Path) -> list[Path]:
    subdirs = sorted(child for child in root.iterdir()
                     if child.is_dir() and not child.is_symlink() and not child.name.startswith(".")
                     and child.name not in _SKIP_DIRS)
    return [root, *subdirs[:_MAX_SUBDIRS]]


def discover_recipes(checkout: str) -> list[Recipe]:
    """Every launch command the checkout's project files name; nothing is run."""
    root, repo = Path(checkout), repository_key(checkout)
    recipes = []
    for folder in _candidate_folders(root):
        rel = "." if folder == root else folder.relative_to(root).as_posix()
        recipes += [Recipe(id=recipe_id(repo, rel, command), command=command, cwd=rel, source=source)
                    for command, source in _folder_commands(folder)]
    return recipes


def _store_path() -> Path:
    return get_hermes_home() / "preview" / "trusted_recipes.json"


def _load_store() -> dict:
    try:
        data = json.loads(_store_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data.get("recipes") if isinstance(data, dict) and isinstance(data.get("recipes"), dict) else {}


def trusted_recipe_ids() -> frozenset[str]:
    return frozenset(_load_store())


def trust_recipe(checkout: str, recipe: Recipe) -> None:
    """Record the user's approval of *recipe* (exact command + folder) for this repository."""
    entry = {**asdict(recipe), "repository": repository_key(checkout), "platform": sys.platform,
             "approved_at": time.time()}
    with _store_lock:
        recipes = _load_store()
        recipes[recipe.id] = entry
        atomic_json_write(_store_path(), {"version": 1, "recipes": recipes})
