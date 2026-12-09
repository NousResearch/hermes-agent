"""The ``build/prepare`` step: the trusted install stamp staged into the PR's build context."""
from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

TRUSTED_ROOT = Path(__file__).resolve().parents[3]
STAMP_NAME = "install-stamp.json"

Runner = Callable[[list[str], Path], None]


class ContextRefused(Exception):
    """The PR's build context cannot be used safely."""


def run_stamp(argv: list[str], cwd: Path) -> None:
    subprocess.run(argv, cwd=cwd, check=True)


def stamp_argv(output: Path, *, head_sha: str, pr: int, base: str, version: str, distance: str,
               commit_date: str) -> list[str]:
    return []


def check_context(source_dir: Path) -> None:
    """Refuse a context whose Dockerfile, ignore files or root are not what they claim."""


def stage_stamp(source_dir: Path, data: bytes) -> None:
    (source_dir / STAMP_NAME).write_bytes(data)


def main(env: Mapping[str, str], *, run: Runner = run_stamp) -> int:
    return 0
