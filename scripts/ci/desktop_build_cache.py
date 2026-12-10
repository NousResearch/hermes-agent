"""Describe the desktop dependency snapshot using only the runner's stdlib.

Actions transports provider directories directly, including pnpm's
content-addressed store. Restored bytes are candidates: preparation must still
admit them. This module never provisions tools or certifies a cache hit as prepared.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hermes_agent.compat.paths import current_path
from scripts.ci.pnpm_lock import section_keys
from scripts.ci.setup_toolchain import current_target, file_commands


CACHE_DOMAINS = ("tools", "python/runtime", "python/build", "pnpm/store", "native", "packager")
_INPUT_FILES = (
    "pnpm-lock.yaml", "pnpm-workspace.yaml",
    "pyproject.toml", "uv.lock", "pm/lock.json", "pm/pyproject.toml", "pm/uv.lock",
    "scripts/ci/desktop_build_cache.py", "scripts/ci/setup_toolchain.py", "scripts/ci/pnpm_lock.py",
    "scripts/build/node-deps.mjs", "scripts/build/electron-runtime.mjs", "scripts/build/pnpm-lock.mjs",
    "scripts/build/node-deps-lock.mjs", "scripts/build/node-deps-heartbeat.mjs",
    "scripts/build/node-deps-watcher.mjs", "scripts/build/node-deps-relay.mjs",
    "scripts/build/frontend-common.mjs", "scripts/build/python.mjs",
    "scripts/build/transient-failures.mjs", "scripts/build/transient-failures.json",
    "scripts/build/windows-deps.ps1", "scripts/windows-build-deps.ps1",
    "apps/desktop/scripts/stage-native-deps.mjs", "apps/desktop/scripts/prepare-packaging-tools.mjs",
    "apps/desktop/scripts/utils.mjs", "apps/desktop/scripts/macos-sysroot.mjs",
    "apps/desktop/scripts/build-command-screenshot-monitor.mjs",
    "apps/desktop/scripts/build-hud-modifier-monitor.mjs",
    "apps/desktop/electron/native/command-screenshot-monitor.m",
    "apps/desktop/electron/native/hud-modifier-gesture.h",
    "apps/desktop/electron/native/hud-modifier-gesture.cs",
    "apps/desktop/electron/native/hud-modifier-monitor.m",
    "apps/desktop/electron/native/hud-modifier-monitor-win.cs",
    "apps/desktop/electron/native/hud-modifier-monitor-x11.c",
    "apps/desktop/scripts/windows-bundle-tools.mjs", "apps/desktop/scripts/prepared-native-deps.mjs",
    "apps/desktop/scripts/prepared-packaging.mjs", "apps/desktop/scripts/prepare-dmgbuild.mjs",
    "apps/desktop/scripts/probe-prepared-native.mjs",
    # Shared Python modules preparation imports from outside the globbed packages below, mostly
    # inside functions. A new late import of such a module must be added here by hand.
    "scripts/releases/versioning.py", "scripts/releases/semver.py",
    "scripts/releases/bundle_env.py", "scripts/releases/commit_build.py", "scripts/termux/deb_version.py",
    "hermes_cli/__init__.py", "hermes_cli/release_channels.py", "hermes_cli/update_channel.py",
    "hermes_cli/runtime_state.py", "hermes_constants.py", "hermes_platform/__init__.py",
    "hermes_platform/resolver/__init__.py", "hermes_platform/resolver/base.py",
    "hermes_platform/resolver/core.py", "hermes_platform/resolver/known_dirs.py", "hermes_agent/__init__.py",
)
# Python packages preparation owns (or, for pm/, depends on throughout): keyed whole, so a new
# module or a new late import inside them needs no list edit.
_INPUT_GLOBS = ("pm/*.py", "scripts/bundles/*.py", "scripts/build/*.py", "apps/desktop/scripts/*.py",
                "hermes_agent/compat/*.py")


def input_files(source: Path, importers: list[str]) -> list[str]:
    """The repo-relative files the exact-input restore key hashes."""
    files: set[str] = set(_INPUT_FILES)
    for pattern in _INPUT_GLOBS:
        files.update(path.relative_to(source).as_posix() for path in source.glob(pattern))
    files.update((Path(path) / "package.json").as_posix() for path in importers)
    return sorted(files)


def _input_digest(source: Path, importers: list[str]) -> str:
    # A coarse lookup hint, not a second receipt or dependency resolver. Owner
    # admission remains necessary even when this digest matches exactly.
    digest = hashlib.sha256()
    for name in input_files(source, importers):
        # Keyed by the listed name, read where the file lives now: a move keeps the key.
        path = source / current_path(name)
        digest.update(name.encode() + b"\0")
        digest.update(path.read_bytes() if path.is_file() else b"<missing>")
        digest.update(b"\0")
    return digest.hexdigest()


def _cache_path(path: Path) -> str:
    if any(char in str(path) for char in "*?[]!\r\n\0") or path.resolve() != path:
        raise ValueError(f"unsafe cache path: {path}")
    return str(path)


def describe_cache(source: Path, cache: Path, producer: str, *, work: Path | None = None) -> dict:
    source, cache = source.resolve(), cache.resolve()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", producer):
        raise ValueError("producer must be a nonempty cache namespace")
    if os.environ.get("HERMES_HOME") and cache.is_relative_to(Path(os.environ["HERMES_HOME"]).resolve()):
        raise ValueError("cache must be separate from HERMES_HOME")
    payload_only = producer == "payload-test"
    importers = [] if payload_only else section_keys(
        (source / "pnpm-lock.yaml").read_text(encoding="utf-8-sig"), "importers")
    # node_modules is never transported: it lives in the checkout, which no cache
    # path may contain. pnpm's content-addressed store (pnpm/store) is what saves
    # work on the next run.
    domains = ("tools", "python/runtime", "native") if payload_only else CACHE_DOMAINS
    paths = [_cache_path(cache / domain) for domain in domains]
    private_roots = {"source": source, "work": work,
                     "HERMES_HOME": Path(os.environ["HERMES_HOME"]) if os.environ.get("HERMES_HOME") else None}
    for name, private in private_roots.items():
        if private is not None and any(private.resolve().is_relative_to(Path(path)) for path in paths):
            raise ValueError(f"{name} must be outside every reusable cache path")
    target = current_target()
    host = hashlib.sha256(json.dumps([
        platform.platform(), os.environ.get("ImageOS", ""), os.environ.get("ImageVersion", ""),
    ]).encode()).hexdigest()[:16]
    prefix = f"desktop-inputs-v1-{producer}-{target}-{host}-"
    input_prefix = f"{prefix}{_input_digest(source, importers)}-"
    run = "-".join(os.environ.get(name, default) for name, default in (
        ("GITHUB_RUN_ID", "local"), ("GITHUB_RUN_ATTEMPT", "1"), ("GITHUB_JOB", "desktop"),
    ))
    return {"target": target, "paths": paths, "restore_keys": [input_prefix, prefix],
            "key": input_prefix + run}


def restore_state_path(work: Path) -> Path:
    resolved = work.resolve()
    return resolved.parent / f".{resolved.name}.cache-restore-state.json"


def cache_fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for index, root in enumerate(paths):
        digest.update(f"root:{index}\0".encode())
        if not root.exists():
            continue
        entries: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames.sort()
            filenames.sort()
            rel_dir = Path(dirpath).relative_to(root).as_posix()
            for name in filenames:
                full = Path(dirpath) / name
                rel = name if rel_dir == "." else f"{rel_dir}/{name}"
                try:
                    stat = full.lstat()
                except OSError:
                    continue
                entries.append(f"f:{rel}:{stat.st_size}:{stat.st_mtime_ns}")
            for name in dirnames:
                full = Path(dirpath) / name
                if full.is_symlink():
                    rel = name if rel_dir == "." else f"{rel_dir}/{name}"
                    try:
                        entries.append(f"l:{rel}:{os.readlink(full)}")
                    except OSError:
                        continue
        for entry in entries:
            digest.update(entry.encode("utf-8", errors="surrogateescape") + b"\0")
    return digest.hexdigest()


def prune_stale_runtime_partitions(cache: Path, work: Path | None) -> int:
    if work is None:
        return 0
    prepared_file = work.resolve() / "prepared.json"
    if not prepared_file.is_file():
        return 0
    try:
        prepared = json.loads(prepared_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return 0
    active = prepared.get("native_toolchain") if isinstance(prepared, dict) else None
    if not isinstance(active, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", active):
        return 0
    runtime_root = cache.resolve() / "python/runtime"
    if not (runtime_root / active).is_dir():
        return 0
    pruned = 0
    for child in sorted(runtime_root.iterdir()):
        if child.name == active or not re.fullmatch(r"[0-9a-f]{32}", child.name):
            continue
        if not child.is_dir() or child.is_symlink():
            continue
        shutil.rmtree(child, ignore_errors=True)
        pruned += 1
    return pruned


def record_restore(work: Path, paths: list[Path], *, matched_key: str, input_prefix: str) -> dict:
    exact_input_hit = bool(matched_key and input_prefix and matched_key.startswith(input_prefix))
    state = {
        "matched_key": matched_key,
        "exact_input_hit": exact_input_hit,
        "fingerprint": cache_fingerprint(paths) if exact_input_hit else "",
    }
    target = restore_state_path(work)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(state), encoding="utf-8")
    return state


def prepare_save(cache: Path, work: Path, paths: list[Path], *, input_prefix: str) -> dict:
    pruned = prune_stale_runtime_partitions(cache, work)
    state_file = restore_state_path(work)
    needs_save = True
    reason = "no-restore-state"
    if pruned > 0:
        reason = f"pruned-{pruned}-stale-runtime-partitions"
    elif state_file.is_file():
        try:
            prior = json.loads(state_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            prior = {}
        matched = prior.get("matched_key", "")
        if (
            prior.get("exact_input_hit") is True
            and isinstance(matched, str)
            and matched.startswith(input_prefix)
            and prior.get("fingerprint")
            and cache_fingerprint(paths) == prior["fingerprint"]
        ):
            needs_save = False
            reason = "unchanged-exact-input-hit"
        else:
            reason = "cache-updated"
    return {"needs_save": needs_save, "pruned": pruned, "reason": reason}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["describe", "record-restore", "prepare-save"])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--producer")
    parser.add_argument("--paths-json")
    parser.add_argument("--matched-key", default="")
    parser.add_argument("--input-prefix", default="")
    args = parser.parse_args()
    if args.phase == "describe":
        if args.source is None or not args.producer:
            parser.error("describe requires --source and --producer")
        description = describe_cache(args.source, args.cache, args.producer, work=args.work)
        if os.environ.get("GITHUB_OUTPUT"):
            file_commands("GITHUB_OUTPUT", {
                "cache-key": description["key"], "cache-paths": json.dumps(description["paths"]),
                "input-prefix": description["restore_keys"][0], "restore-prefix": description["restore_keys"][1],
            })
        print(json.dumps(description))
        return
    if args.work is None or not args.paths_json:
        parser.error(f"{args.phase} requires --work and --paths-json")
    paths = [Path(item) for item in json.loads(args.paths_json)]
    if args.phase == "record-restore":
        state = record_restore(args.work, paths, matched_key=args.matched_key, input_prefix=args.input_prefix)
        print(json.dumps(state))
        return
    result = prepare_save(args.cache, args.work, paths, input_prefix=args.input_prefix)
    if os.environ.get("GITHUB_OUTPUT"):
        file_commands("GITHUB_OUTPUT", {"needs-save": "true" if result["needs_save"] else "false"})
    print(json.dumps(result))


if __name__ == "__main__":
    main()