"""The ``build/prepare`` step: the trusted install stamp staged into the PR's build context.

The stamp is written by ``scripts/write_install_stamp.py`` of the trusted checkout (the
default-branch commit this package runs from), outside the PR tree, with every value taken from
the ``auth``/``plan`` outputs. The PR tree is then checked without following links: its root,
``Dockerfile`` and ignore files must be what they claim, since a symlinked Dockerfile or ignore
file could make BuildKit read a runner file. The stamp is staged as a new regular file through
a directory descriptor opened with ``O_NOFOLLOW``, after removing whatever the PR put under
that name; nothing else is written into the PR tree and no PR file is executed here.
"""
from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

from scripts.ci.docker_preview import actions, pr, tags

TRUSTED_ROOT = Path(__file__).resolve().parents[3]
STAMP_NAME = "install-stamp.json"
MAX_DOCKERFILE_BYTES = 1024 * 1024
IGNORE_FILES = (".dockerignore", "Dockerfile.dockerignore")
VARIANTS = ("slim", "desktop")
# A release, or a dev build: distance, then git's unique abbreviation of the head. `--short=7` is a
# minimum, so it has 7 to 40 hex digits. The seven-digit tag commit is tags.py's, not this.
VERSION_PATTERN = re.compile(
    r"(?:0|[1-9][0-9]{0,2})\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:\+[1-9][0-9]*\.g[0-9a-f]{7,40})?")
_COUNT = re.compile(r"0|[1-9][0-9]*")

Runner = Callable[[list[str], Path], None]


class ContextRefused(Exception):
    """The PR's build context cannot be used safely."""


def run_stamp(argv: list[str], cwd: Path) -> None:
    subprocess.run(argv, cwd=cwd, check=True, timeout=120)


def stamp_argv(output: Path, *, head_sha: str, pr: int, base: str, version: str, distance: str,
               commit_date: str) -> list[str]:
    return [sys.executable, str(TRUSTED_ROOT / "scripts" / "write_install_stamp.py"), "--output", str(output),
            "--distribution", "docker", "--update-mechanism", "external", "--source", "ci",
            "--commit", head_sha, "--branch", f"pr-{pr}", "--base-version", base, "--display-version", version,
            "--distance", distance, "--commit-date", commit_date]


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def check_context(source_dir: Path) -> None:
    """Refuse a context whose root, Dockerfile or ignore files are not what they claim."""
    root = _lstat(source_dir)
    if root is None or not stat.S_ISDIR(root.st_mode):
        raise ContextRefused("the source directory is not a real directory")
    dockerfile = _lstat(source_dir / "Dockerfile")
    if dockerfile is None or not stat.S_ISREG(dockerfile.st_mode):
        raise ContextRefused("Dockerfile is not a regular file")
    if dockerfile.st_size > MAX_DOCKERFILE_BYTES:
        raise ContextRefused("Dockerfile is larger than 1 MiB")
    for name in IGNORE_FILES:
        entry = _lstat(source_dir / name)
        if entry is not None and not stat.S_ISREG(entry.st_mode):
            raise ContextRefused(f"{name} is not a regular file")


def stage_stamp(source_dir: Path, data: bytes) -> None:
    """Write ``data`` as a new regular file ``install-stamp.json`` in ``source_dir``, never through
    a link: whatever entry the PR put under that name is removed first (a directory refuses)."""
    try:
        directory = os.open(source_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        raise ContextRefused("the source directory cannot be opened without following a link") from None
    try:
        try:
            entry = os.stat(STAMP_NAME, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            entry = None
        if entry is not None:
            if stat.S_ISDIR(entry.st_mode):
                raise ContextRefused(f"{STAMP_NAME} is a directory in the source tree")
            os.unlink(STAMP_NAME, dir_fd=directory)
        handle = os.open(STAMP_NAME, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=directory)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(handle, view):]
            os.fsync(handle)
        finally:
            os.close(handle)
    finally:
        os.close(directory)


def _valid(env: Mapping[str, str]) -> bool:
    try:
        tags.render(env.get("BASE", ""), int(env.get("PR", "0")), env.get("HEAD_SHA", ""))
    except (tags.PreviewTagError, ValueError):
        return False
    return (pr.PR_PATTERN.fullmatch(env.get("PR", "")) is not None
            and pr.SHA_PATTERN.fullmatch(env.get("HEAD_SHA", "")) is not None
            and VERSION_PATTERN.fullmatch(env.get("VERSION", "")) is not None
            and _COUNT.fullmatch(env.get("DISTANCE", "")) is not None
            and _COUNT.fullmatch(env.get("COMMIT_DATE", "")) is not None
            and env.get("VARIANT") in VARIANTS
            and bool(env.get("RUNNER_TEMP")) and bool(env.get("SOURCE_DIR")))


def main(env: Mapping[str, str], *, run: Runner = run_stamp) -> int:
    if not _valid(env):
        actions.annotate("error", "Preview context refused", "the build inputs are not valid")
        return 1
    source = Path(env["SOURCE_DIR"])
    output = Path(env["RUNNER_TEMP"]) / "stamp" / STAMP_NAME
    try:
        check_context(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        run(stamp_argv(output, head_sha=env["HEAD_SHA"], pr=int(env["PR"]), base=env["BASE"],
                       version=env["VERSION"], distance=env["DISTANCE"], commit_date=env["COMMIT_DATE"]), TRUSTED_ROOT)
        stage_stamp(source, output.read_bytes())
    except ContextRefused as refused:
        actions.annotate("error", "Preview context refused", str(refused))
        return 1
    print(f"staged the trusted install stamp for PR #{env['PR']} ({env['VARIANT']})")
    return 0
