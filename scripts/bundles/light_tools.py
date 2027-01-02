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


_LIBATOMIC = "libatomic.so.1"
# The real program keeps the name `node`, and stays one folder below the tree npm installs into. LD_LIBRARY_PATH reaches
# what Node starts, so it is set only where the system has no copy, and its folder holds this one library.
_NODE_LAUNCHER = """#!/bin/sh
self=$0
[ -L "$self" ] && self=$(readlink -f "$self")
here=${{self%/*}}/../libexec
for system in /lib/{triple} /usr/lib/{triple} /lib64 /usr/lib64 /usr/lib; do
  [ -e "$system/{library}" ] && exec "$here/node" "$@"
done
LD_LIBRARY_PATH=$here/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}} exec "$here/node" "$@"
"""


def carry_libatomic(node: Path, target: str) -> None:
    """Official Linux Node needs libatomic, which a stock Ubuntu lacks; install.sh may ask for sudo, an app may not."""
    triple = {"linux-x64": "x86_64-linux-gnu", "linux-arm64": "aarch64-linux-gnu"}[target]
    found = next((path for folder in (f"/lib/{triple}", f"/usr/lib/{triple}", "/lib64", "/usr/lib64", "/usr/lib")
                  if (path := Path(folder) / _LIBATOMIC).is_file()), None)
    if found is None:
        raise FileNotFoundError(f"{_LIBATOMIC} is missing on this build machine; install libatomic1")
    lib = node / "libexec/lib"
    lib.mkdir(parents=True)
    shutil.copyfile(found, lib / _LIBATOMIC)
    (node / "bin/node").rename(node / "libexec/node")
    launcher = node / "bin/node"
    launcher.write_text(_NODE_LAUNCHER.format(triple=triple, library=_LIBATOMIC), encoding="utf-8")
    launcher.chmod(0o755)


def toolkit_id(lock: dict, target: str) -> str:
    """Changes exactly when a tool in the toolkit does, so an update replaces the user's copy only then."""
    packages: dict = {name: [lock["packages"][name]["version"], lock["packages"][name]["artifacts"][target]] for name in TOOLKIT}
    packages["launcher"] = _NODE_LAUNCHER if target.startswith("linux-") else None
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
    if target.startswith("linux-"):
        carry_libatomic(next(out.glob("node-*")), target)
    lock = json.loads((source / "pm/lock.json").read_text(encoding="utf-8-sig"))
    facts = {"id": toolkit_id(lock, target), "python": next(out.glob("python-*")).name}
    (out / "toolkit.json").write_text(json.dumps(facts) + "\n", encoding="utf-8")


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
