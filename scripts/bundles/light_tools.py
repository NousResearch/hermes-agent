"""The tools Desktop puts outside the app for a remote agent on the user's computer (electron/light-tools.ts).

Hermes Light carries them whole. Full Desktop has them in its agent payload already, so it carries only what changes in
the copy: the launchers and libraries below, and toolkit.json, which says what to copy.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

# The pins full Desktop ships, by the name the settings row shows. On Windows Git is the `git` package, in Light still packed.
_PROGRAMS = {"python": "Python", "node": "Node.js", "uv": "uv", "ripgrep": "ripgrep", "portable-git": "Git",
             "cua-driver": "cua-driver"}
# C headers only an addon build reads, and node-gyp downloads its own; debug symbols.
_UNUSED = ("node-*/include", "python-*/*.pdb", "python-*/DLLs/*.pdb")

_LIBATOMIC = "libatomic.so.1"
_LIBCURL = "libcurl.so.4"
_TRIPLE = {"linux-x64": "x86_64-linux-gnu", "linux-arm64": "aarch64-linux-gnu"}
_LOADER = {"linux-x64": "/lib64/ld-linux-x86-64.so.2", "linux-arm64": "/lib/ld-linux-aarch64.so.1"}
# glibc's own, which must match the loader.
_GLIBC = ("ld-linux", "libc.so", "libdl.so", "libm.so", "libpthread.so", "libresolv.so", "librt.so", "linux-vdso")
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
# Git starts this for https. The loader takes the folder as an argument, so what Git starts next never sees it. A system
# libcurl is not used: some carry no symbol versions, and then each command prints a warning. The carried one looks for
# certificates where Ubuntu keeps them; elsewhere it is told, unless the user's settings name some.
_CURL_LAUNCHER = """#!/bin/sh
here=${{0%/*}}/../curl
if [ -z "$GIT_SSL_CAINFO" ] && [ ! -e /etc/ssl/certs/ca-certificates.crt ] &&
  ! "$here/../git-core/git" config --get-urlmatch http.sslCAInfo "$2" >/dev/null 2>&1; then
  for ca in /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/ca-bundle.pem "$here/../../ssl/cacert.pem"; do
    [ -e "$ca" ] && export GIT_SSL_CAINFO="$ca" && break
  done
fi
exec {loader} --library-path "$here/lib" "$here/{program}" "$@"
"""

Moves = list[tuple[str, str]]


def _system_library(name: str, target: str) -> Path:
    triple = _TRIPLE[target]
    found = next((path for folder in (f"/lib/{triple}", f"/usr/lib/{triple}", "/lib64", "/usr/lib64", "/usr/lib")
                  if (path := Path(folder) / name).is_file()), None)
    if found is None:
        raise FileNotFoundError(f"{name} is missing on this build machine; install {name.split('.')[0]}{name[-1]}")
    return found


def _launch(tree: Path, program: str, real: str, launcher: str) -> tuple[str, str]:
    """Put *launcher* in *program*'s place. In full Desktop *tree* has no programs: the app makes the move in its copy."""
    path = tree / program
    (tree / real).parent.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.rename(tree / real)
    path.write_text(launcher, encoding="utf-8")
    path.chmod(0o755)
    return program, real


def carry_libatomic(node: Path, target: str) -> Moves:
    """Official Linux Node needs libatomic, which a stock Ubuntu lacks; install.sh may ask for sudo, an app may not."""
    lib = node / "libexec/lib"
    lib.mkdir(parents=True)
    shutil.copyfile(_system_library(_LIBATOMIC, target), lib / _LIBATOMIC)
    launcher = _NODE_LAUNCHER.format(triple=_TRIPLE[target], library=_LIBATOMIC)
    return [_launch(node, "bin/node", "libexec/node", launcher)]


def carry_libcurl(git: Path, target: str, programs: Path) -> Moves:
    """The pinned Linux Git links the system's libcurl, which a stock Ubuntu lacks. *programs*: its libexec/git-core."""
    curl = _system_library(_LIBCURL, target)
    lib = git / "libexec/curl/lib"
    lib.mkdir(parents=True)
    shutil.copyfile(curl, lib / _LIBCURL)
    for line in subprocess.check_output(["ldd", str(curl)], text=True, encoding="utf-8", timeout=60).splitlines():
        name, _, path = line.strip().partition(" => ")
        if path.startswith("/") and not name.startswith(_GLIBC):
            shutil.copyfile(path.split(" (")[0], lib / name)
    linked = [path.name for path in sorted(programs.iterdir())
              if not path.is_symlink() and path.is_file() and f"{_LIBCURL}\0".encode() in path.read_bytes()]
    return [_launch(git, f"libexec/git-core/{name}", f"libexec/curl/{name}",
                    _CURL_LAUNCHER.format(loader=_LOADER[target], program=name)) for name in linked]


def toolkit(target: str, *, payload: bool = False) -> tuple[str, ...]:
    """What a build for *target* gives agents. Full Desktop already runs the cua-driver in its payload, where macOS has
    granted it the screen and input."""
    left_out = {"portable-git"} if target.startswith("win32-") else set()
    return tuple(name for name in _PROGRAMS if name not in left_out | ({"cua-driver"} if payload else set()))


def toolkit_id(lock: dict, target: str, names: tuple[str, ...], out: Path) -> str:
    """Changes exactly when a tool or a carried library does, so an update replaces the user's copy only then."""
    packages: dict = {name: [lock["packages"][name]["version"], lock["packages"][name]["artifacts"][target]] for name in names}
    if target.startswith("linux-"):
        packages["launchers"] = [_NODE_LAUNCHER, _CURL_LAUNCHER]
        packages["libraries"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for folder in ("node-*/libexec/lib", "portable-git-*/libexec/curl/lib")
                                 for path in out.glob(f"{folder}/*")}
    return hashlib.sha256(json.dumps(packages, sort_keys=True).encode()).hexdigest()[:16]


def _carry_libraries(out: Path, tools: Path, target: str) -> Moves:
    if not target.startswith("linux-"):
        return []
    node, git = (_entry(tools, name) for name in ("node", "portable-git"))
    return [(f"{entry}/{program}", f"{entry}/{real}") for entry, moves in (
        (node, carry_libatomic(out / node, target)),
        (git, carry_libcurl(out / git, target, tools / git / "libexec/git-core"))) for program, real in moves]


def _entry(tools: Path, name: str) -> str:
    return next(tools.glob(f"{name}-*")).name


def _write_facts(source: Path, out: Path, target: str, names: tuple[str, ...], tools: Path, **copy: object) -> None:
    lock = json.loads((source / "pm/lock.json").read_text(encoding="utf-8-sig"))
    facts = {"id": toolkit_id(lock, target, names, out), "python": _entry(tools, "python"),
             "programs": [_PROGRAMS[name] for name in names], **copy}
    (out / "toolkit.json").write_text(json.dumps(facts) + "\n", encoding="utf-8")


def _empty_output(source: Path) -> Path:
    out = source / "apps/desktop/build/device-tools"
    shutil.rmtree(out, ignore_errors=True)
    return out


def stage_toolkit(source: Path, tools: Path, target: str, *, cache: Path | None = None) -> None:
    from pm import prepare_tools, stage_tools

    out, names = _empty_output(source), toolkit(target)
    prepare_tools(names, out=tools, target=target, cache=cache)
    stage_tools(names, source_store=tools, out=out, target=target)
    for pattern in _UNUSED:
        for path in out.glob(pattern):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    for path in out.iterdir():  # PM's own records: nothing reads them, and they name this build machine
        if not path.is_dir():
            path.unlink()
        elif path.name.startswith((".", "fetch-")):
            shutil.rmtree(path)
    _carry_libraries(out, out, target)
    _write_facts(source, out, target, names, out)


def stage_payload_toolkit(source: Path, payload: Path, target: str) -> None:
    """Full Desktop: what its copy of the payload's tools needs besides them."""
    out, names, tools = _empty_output(source), toolkit(target, payload=True), payload / "tools"
    out.mkdir(parents=True)
    _write_facts(source, out, target, names, tools, copy=[_entry(tools, name) for name in names],
                 skip=[path.relative_to(tools).as_posix() for pattern in _UNUSED for path in tools.glob(pattern)],
                 moves=_carry_libraries(out, tools, target))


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
