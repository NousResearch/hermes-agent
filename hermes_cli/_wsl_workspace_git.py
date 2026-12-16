"""Run Kanban workspace Git in the distro that owns a Windows WSL UNC path."""

from __future__ import annotations

import codecs
import ntpath
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, cast

from hermes_cli._subprocess_compat import (
    _DISCOVERY_KEYS_REGEXP,
    _FILTER_COMMAND_KEY,
    _GIT_CONFIG_OVERRIDES,
    _HOOK_EVENT_KEY,
    _INCLUDE_KEY,
    _MAX_FILTER_KEYS,
    _MAX_SUBMODULE_REPOS,
    _honours_no_lazy_fetch,
    bounded_probe_run,
    harden_git_argv,
)
from hermes_platform.resolver import system_tool

_UNC = re.compile(r"^//(?:\?/UNC/)?(wsl\.localhost|wsl\$)(?:/([^/]*)(/.*)?)?$", re.IGNORECASE | re.DOTALL)
_INVALID_DISTRO_CHAR = re.compile(r'[\x00-\x1f<>:"|?*]')


@dataclass(frozen=True)
class WslPath:
    share: str
    distro: str
    posix: str

    @property
    def distro_key(self) -> str:
        return ntpath.normcase(self.distro)

    def unc(self, absolute: str) -> str:
        if not absolute.startswith("/") or absolute.startswith("//") or "\\" in absolute:
            raise ValueError("WSL Git did not return a Windows-representable absolute path")
        return f"//{self.share}/{self.distro}{absolute}"


def parse_wsl_unc(path: str) -> WslPath | None:
    """Return None only for non-WSL paths, never for a malformed WSL share."""
    match = _UNC.fullmatch(path.replace("\\", "/"))
    if match is None:
        return None
    share, distro, posix = match.groups()
    if not distro or distro.startswith("-") or distro.endswith((".", " ")) or _INVALID_DISTRO_CHAR.search(distro):
        raise ValueError("Missing or invalid WSL distribution name in workspace path")
    return WslPath(share, distro, "/" + (posix or "").lstrip("/"))


def wsl_path(path: str | os.PathLike[str]) -> WslPath | None:
    return parse_wsl_unc(os.fspath(path)) if os.name == "nt" else None


def check_worktree_domain(repo: WslPath | None, target: WslPath | None) -> None:
    if (repo or target) and (not repo or not target or repo.distro_key != target.distro_key):
        raise ValueError("A WSL Git worktree and its repository must be in the same WSL distribution")


def _launcher() -> str:
    exe = system_tool("wsl.exe")
    if not os.path.isfile(exe):
        raise RuntimeError("WSL workspace Git requires wsl.exe")
    return exe


def _git_argv(exe: str, distro: str, args: Sequence[str], pins: dict[str, str], timeout: float) -> list[str]:
    # Windows env= is not inherited by WSL in general. Start from an empty Linux environment
    # and inject all pins there; env pins also reach Git's own children (checkout/status).
    config = [f"GIT_CONFIG_COUNT={len(pins)}"]
    for i, (key, value) in enumerate(pins.items()):
        config.extend((f"GIT_CONFIG_KEY_{i}={key}", f"GIT_CONFIG_VALUE_{i}={value}"))
    return [
        exe, "-d", distro, "--cd", "/", "--exec", "/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "LC_ALL=C",
        "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null", "GIT_TERMINAL_PROMPT=0",
        "GIT_NO_LAZY_FETCH=1", "GIT_ALLOW_PROTOCOL=", "GIT_OPTIONAL_LOCKS=0", *config,
        # Killing wsl.exe on the host does not guarantee its Linux child is killed.
        "/usr/bin/timeout", "--kill-after=1s", f"{timeout}s", "/usr/bin/git", *args,
    ]


def _config_keys(probe, cwd: str, *source: str) -> list[str]:
    # Never evaluate repository includes here. Their conditions can change during checkout, so
    # refuse any include rather than treating a probe's current effective config as exhaustive.
    result = probe(["-C", cwd, "config", *source, "--no-includes", "--name-only", "-z", "--get-regexp",
                    _DISCOVERY_KEYS_REGEXP])
    if result.returncode not in (0, 1):
        raise RuntimeError("WSL Git config discovery failed")
    keys = result.stdout.split("\0")[:-1]
    if any(_INCLUDE_KEY.fullmatch(key) for key in keys):
        raise RuntimeError("WSL workspace Git refuses repository config includes")
    return keys


def _submodule_roots(probe, repo: WslPath, cwd: str) -> list[str]:
    result = probe(["-C", cwd, "ls-files", "--stage", "-z", ":/"])
    if result.returncode:
        raise RuntimeError("WSL Git submodule discovery failed")
    roots = []
    for entry in result.stdout.split("\0"):
        meta, _, rel = entry.partition("\t")
        if not meta.startswith("160000 "):
            continue
        path = cwd.rstrip("/") + "/" + rel
        try:
            Path(repo.unc(path), ".git").lstat()
        except FileNotFoundError:
            continue
        roots.append(path)
    return roots


def _pins_for_keys(keys: list[str]) -> dict[str, str]:
    pins: dict[str, str] = {}
    for key in keys:
        if hook := _HOOK_EVENT_KEY.fullmatch(key):
            pins[f"hook.{hook[1]}.enabled"] = "false"
        elif _FILTER_COMMAND_KEY.fullmatch(key):
            pins[key] = ""
            pins[key.rsplit(".", 1)[0] + ".required"] = "false"
    return pins


def _discovery_pins(probe, repo: WslPath, paths: list[str], *, adding: bool) -> dict[str, str]:
    pins: dict[str, str] = {}
    seen: set[str] = set()
    while paths:
        cwd = paths.pop()
        if cwd in seen:
            continue
        if len(seen) >= _MAX_SUBMODULE_REPOS:
            raise RuntimeError("WSL Git submodule discovery limit exceeded")
        seen.add(cwd)
        top = probe(["-C", cwd, "rev-parse", "--show-toplevel"])
        if top.returncode or top.stdout.removesuffix("\n") != cwd:
            raise RuntimeError("WSL Git discovery requires the checkout root")
        pins.update(_pins_for_keys(_config_keys(probe, cwd)))
        if adding and cwd == repo.posix:
            # Worktree add can copy config.worktree and read it from a different gitdir.
            copied = probe(["-C", cwd, "rev-parse", "--path-format=absolute", "--git-path", "config.worktree"])
            if copied.returncode:
                raise RuntimeError("WSL Git worktree config discovery failed")
            pins.update(_pins_for_keys(_config_keys(probe, cwd, "--file", copied.stdout.removesuffix("\n"))))
        if len(pins) > _MAX_FILTER_KEYS:
            raise RuntimeError("WSL Git filter discovery limit exceeded")
        paths.extend(_submodule_roots(probe, repo, cwd))
    return pins


def _worktree_args(repo: WslPath, args: Sequence[str]) -> tuple[list[str], list[str]]:
    paths = [repo.posix]
    args = list(args)
    if args[:2] in (["worktree", "add"], ["worktree", "remove"]):
        # Kanban's add ends in <path> <ref>; remove ends in <path>.
        index = len(args) - (2 if args[1] == "add" else 1)
        target = wsl_path(args[index])
        check_worktree_domain(repo, target)
        assert target is not None
        args[index:index + 1] = ["--", target.posix]
        if args[1] == "remove":
            paths.append(target.posix)  # Git's dirty check also loads the linked checkout's config.
    return args, paths


def _decode_diagnostic(data: bytes) -> str:
    # wsl.exe can emit UTF-16LE without a BOM, unlike native Git's diagnostics.
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", "replace")
    if b"\0" in data:
        return data.decode("utf-16-le", "replace")
    return data.decode("utf-8", "replace")


def run_wsl_git(repo: WslPath, args: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    args, paths = _worktree_args(repo, args)
    exe = _launcher()
    pins = {**_GIT_CONFIG_OVERRIDES, "core.hooksPath": "/dev/null", "submodule.recurse": "false",
            "diff.autoRefreshIndex": "false", "worktree.useRelativePaths": "false"}
    # Keep OS location variables, not profile credentials or WSLENV forwarding rules.
    host_env = {
        name: value
        for name in ("SystemRoot", "SystemDrive", "WINDIR", "USERPROFILE", "LOCALAPPDATA")
        if (value := os.getenv(name)) is not None
    }

    def run(command: Sequence[str], budget: float) -> subprocess.CompletedProcess[str]:
        argv = _git_argv(exe, repo.distro, command, pins, budget)
        result = cast(subprocess.CompletedProcess[bytes] | None,
                      bounded_probe_run(argv, timeout=budget + 3, env=host_env, text=False))
        if result is None:
            raise RuntimeError("WSL workspace Git could not start or timed out")
        if result.returncode:
            diagnostic = _decode_diagnostic(result.stderr or result.stdout)
            return subprocess.CompletedProcess(argv, result.returncode, "", diagnostic)
        try:
            stdout = result.stdout.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RuntimeError("WSL workspace Git returned unrepresentable output") from exc
        return subprocess.CompletedProcess(argv, result.returncode, stdout, result.stderr.decode("utf-8", "replace"))

    version = run(["--version"], 5)
    unavailable = f"Native Git is unavailable in WSL distribution {repo.distro!r}"
    if version.returncode:
        detail = version.stderr.strip()
        raise RuntimeError(f"{unavailable}: {detail!r}" if detail else unavailable)
    match = re.fullmatch(r"git version (\d+)\.(\d+)\.(\d+)(?:[^\r\n]*)\r?\n?", version.stdout)
    if not match:
        raise RuntimeError(unavailable)
    if not _honours_no_lazy_fetch((int(match[1]), int(match[2]), int(match[3]))):
        raise RuntimeError("WSL workspace Git requires a Git version that honors GIT_NO_LAZY_FETCH (2.45.1 or a supported maintenance release)")
    adding = args[:2] == ["worktree", "add"]
    if adding or args[:2] == ["worktree", "remove"] or args[:1] == ["status"]:
        def probe(command):
            return run(command, 5)

        pins.update(_discovery_pins(probe, repo, paths, adding=adding))
    return run(["-C", repo.posix, *harden_git_argv(args)], timeout)
