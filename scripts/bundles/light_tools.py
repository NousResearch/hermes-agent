"""What Hermes Light carries so a remote agent can work on the user's computer (electron/light-tools.ts)."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

# The pins full Desktop ships. Git is added on Windows, still packed; macOS and Linux use the system's (pm Git.gaps).
TOOLKIT = ("python", "node", "uv", "ripgrep", "cua-driver")
# C headers only an addon build reads, and node-gyp downloads its own; debug symbols.
_UNUSED = ("node-*/include", "python-*/*.pdb", "python-*/DLLs/*.pdb")


def toolkit_id(lock: dict, target: str) -> str:
    """Changes exactly when a tool in the toolkit does, so an update replaces the user's copy only then."""
    packages = {name: [lock["packages"][name]["version"], lock["packages"][name]["artifacts"][target]] for name in TOOLKIT}
    return hashlib.sha256(json.dumps(packages, sort_keys=True).encode()).hexdigest()[:16]


def stage_toolkit(source: Path, tools: Path, target: str, *, cache: Path | None = None) -> None:
    from pm import prepare_tools, stage_tools

    out = source / "apps/desktop/build/device-tools"
    shutil.rmtree(out, ignore_errors=True)
    prepare_tools(TOOLKIT, out=tools, target=target, cache=cache)
    stage_tools(TOOLKIT, source_store=tools, out=out, target=target)
    for pattern in _UNUSED:
        for path in out.glob(pattern):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    for path in out.iterdir():  # PM's own records: nothing reads them, and they name this build machine
        if not path.is_dir():
            path.unlink()
        elif path.name.startswith((".", "fetch-")):
            shutil.rmtree(path)
    lock = json.loads((source / "pm/lock.json").read_text(encoding="utf-8"))
    (out / "toolkit.json").write_text(json.dumps({"id": toolkit_id(lock, target)}) + "\n", encoding="utf-8")


def stage_light_git(source: Path, tools: Path, target: str) -> None:
    """Give a Windows Light build the pinned Git, still packed (electron/light-tools.ts unpacks it)."""
    from pm.lock import Lockfile
    from pm.store import Store

    store = Store(tools)
    with store.scratch() as scratch:
        [package] = store.fetch_many(Lockfile(source / "pm/lock.json").artifacts("git", target), scratch)
        staged = source / "apps/desktop/build/portable-git.sfx"
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package, staged)


def stage_light_tools(source: Path, tools: Path, target: str, *, cache: Path | None = None) -> None:
    stage_toolkit(source, tools, target, cache=cache)
    if target.startswith("win32-"):
        stage_light_git(source, tools, target)
