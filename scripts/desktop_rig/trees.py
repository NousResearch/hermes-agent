"""Source trees for legs and machines: refs become reusable detached worktrees, then get built.

A leg or machine names either an existing directory (used as is) or a git ref of this
repository (``origin/main``, ``v1.0.2``, a sha, ``pr:<number>``). Refs check out into a durable
slot under :func:`paths.trees_root`, so the next run at another sha keeps the slot's
``node_modules`` and pays only pnpm's incremental relink. Nothing is ever symlinked between
checkouts: pnpm's own content-addressed store is the shared layer (``node-deps.mjs`` installs
``--frozen-lockfile`` from it, preferring offline), and Electron's binary comes from
``@electron/get``'s download cache through the repo's ``electron-runtime`` preparation.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from scripts.desktop_rig import paths

# What a checkout's own activation leaves on sys.path: its PM env's site-packages.
_VENV_PROBE = (
    "import sys; print(next(p for p in sys.path if p.endswith('site-packages') and '/venv/' in p))"
)
# Inherited activation markers would make another tree's hermes-python reuse THIS tree's env.
_ACTIVATION_VARS = ("__HERMES_ACTIVATED", "HERMES_PYTHON", "PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")


def git(*args: str, cwd: Path = paths.REPO) -> str:
    done = subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True, encoding="utf-8",
                          timeout=600)
    return done.stdout.strip()


def resolve_commit(spec: str) -> str:
    if spec.startswith("pr:"):
        git("fetch", "--quiet", "origin", f"pull/{spec[3:]}/head")
        return git("rev-parse", "FETCH_HEAD")
    try:
        return git("rev-parse", "--verify", "--quiet", f"{spec}^{{commit}}")
    except subprocess.CalledProcessError:
        git("fetch", "--quiet", "origin", spec)
        return git("rev-parse", "FETCH_HEAD")


def checkout(slot: str, spec: str) -> tuple[Path, str]:
    """(tree, sha) for *spec*: an existing directory as is, else the ref in slot *slot*."""
    if Path(spec).is_dir():
        tree = Path(spec).resolve()
        return tree, git("rev-parse", "HEAD", cwd=tree)
    sha = resolve_commit(spec)
    tree = paths.trees_root() / slot
    if (tree / ".git").exists():
        git("checkout", "--quiet", "--detach", "--force", sha, cwd=tree)
    else:
        tree.parent.mkdir(parents=True, exist_ok=True)
        git("worktree", "add", "--quiet", "--detach", "--force", str(tree), sha)
    mark_used(tree)
    return tree, sha


class SlotBusy(Exception):
    """Another process holds the slot's claim."""


@contextmanager
def claim(slot: str) -> Iterator[None]:
    """Hold slot *slot* exclusively (an flock the kernel drops if the holder dies)."""
    import fcntl  # windows-footgun: ok - Linux-only tool (/proc); lazy so imports stay portable

    root = paths.trees_root()
    root.mkdir(parents=True, exist_ok=True)
    with open(root / f"{slot}.lock", "a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SlotBusy(f"slot {slot} is claimed by another desktop-rig process") from None
        yield


def mark_used(tree: Path) -> None:
    stamp = tree.with_name(tree.name + ".used")
    if tree.parent == paths.trees_root():
        stamp.write_text(str(time.time()), encoding="utf-8")


def clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if k not in _ACTIVATION_VARS}


def own_env_python() -> str:
    """The venv interpreter of the env this tool runs in (``scripts/hermes-python`` activated
    it). Fake-home backends need a real venv python: the toolchain python plus a site-packages
    PYTHONPATH exits with "no dependency environment is committed" under a fake HOME."""
    site = next(p for p in sys.path if p.endswith("site-packages") and "/venv/" in p)
    return str(Path(site).parents[2] / "bin" / "python")


def activate(tree: Path, env: dict) -> str:
    """Run the tree's own activation (it syncs the tree's PM env and stages
    ``<tree>/.hermes/bin/hermes``, the launcher Desktop's About reads the version from) and
    return that env's venv python."""
    done = subprocess.run([str(tree / "scripts" / "hermes-python"), "-c", _VENV_PROBE], cwd=tree,
                          env=env, check=True, capture_output=True, text=True, encoding="utf-8", timeout=1800)
    site = Path(done.stdout.strip().splitlines()[-1])
    return str(site.parents[2] / "bin" / "python")


def node_env() -> dict:
    """PATH with PM's pinned node and pnpm in front (the lockfile refuses any other pnpm)."""
    from pm import ensure

    ensure("node")
    # PM composes pnpm's env over the caller's (node first, as pnpm's dependency).
    env = dict(ensure("pnpm", base_env=clean_env()).env)
    env["npm_config_prefer_offline"] = "true"
    return env


# Everything the main-process bundle reads: its sources, configs, build scripts and the
# dependency manifests. The renderer (``apps/desktop/src``) is served live by Vite.
_BUILD_INPUTS = ("apps/desktop", "apps/shared", "package.json", "pnpm-lock.yaml", "pnpm-workspace.yaml",
                 ":(exclude)apps/desktop/src")


def _build_key(tree: Path) -> str:
    """HEAD plus every tracked edit and untracked file (by content) among the build inputs,
    so a dirty ``--leg head=.`` rebuilds whenever anything the bundle reads changed."""
    digest = hashlib.sha256(git("rev-parse", "HEAD", cwd=tree).encode())
    digest.update(subprocess.run(["git", "-C", str(tree), "diff", "HEAD", "--binary", "--", *_BUILD_INPUTS],
                                 check=True, capture_output=True, timeout=60).stdout)
    untracked = git("ls-files", "--others", "--exclude-standard", "-z", "--", *_BUILD_INPUTS, cwd=tree)
    for name in sorted(filter(None, untracked.split("\0"))):
        digest.update(name.encode() + b"\0" + (tree / name).read_bytes())
    return digest.hexdigest()


def _run(argv: list[str], cwd: Path, env: dict, log: Path) -> None:
    with open(log, "ab") as out:
        out.write(f"\n$ {' '.join(argv)}  (in {cwd})\n".encode())
        out.flush()
        subprocess.run(argv, cwd=cwd, env=env, check=True, stdin=subprocess.DEVNULL, stdout=out,
                       stderr=subprocess.STDOUT, timeout=1800)


def prepare_desktop(tree: Path, env: dict, log: Path) -> dict:
    """Install the desktop workspace and bundle the Electron main process for a dev launch
    (renderer comes from Vite). Skips the bundle when the main-process sources are unchanged."""
    timings = {}
    started = time.monotonic()
    _run(["node", "scripts/build/node-deps.mjs", "--source", str(tree), "--workspace", "apps/desktop",
          "--reuse"], tree, env, log)
    timings["node_deps_s"] = round(time.monotonic() - started, 1)
    desktop = tree / "apps" / "desktop"
    stamp = desktop / "dist" / ".desktop-rig-build"
    key = _build_key(tree)
    started = time.monotonic()
    if not stamp.exists() or stamp.read_text(encoding="utf-8-sig") != key:
        _run(["node", "scripts/dev-get-windows.mjs"], desktop, env, log)
        _run(["node", "node_modules/typescript/bin/tsc", "--build", "tsconfig.electron.json"], desktop, env, log)
        _run(["node", "scripts/bundle-electron-main.mjs", "--dev"], desktop, env, log)
        stamp.write_text(key, encoding="utf-8")
    timings["electron_bundle_s"] = round(time.monotonic() - started, 1)
    return timings


def electron_binary(tree: Path) -> Path:
    manifest = (tree / "apps/desktop/node_modules/electron/package.json").resolve()
    binary = manifest.parent / "dist" / "electron"
    if not binary.is_file():
        raise RuntimeError(f"Electron binary missing at {binary}: node-deps did not prepare it")
    return binary

