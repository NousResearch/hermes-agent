"""The ``plan/plan`` step: base release, version, tags and the variants still to build."""
from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping

from scripts.ci.docker_preview import registry

UPSTREAM_URL = "https://github.com/NousResearch/hermes-agent"
VARIANTS = ("slim", "desktop")

Runner = Callable[[list[str]], None]


def run_git(argv: list[str]) -> None:
    subprocess.run(argv, check=True)


def main(env: Mapping[str, str], *, run: Runner = run_git, transport: registry.Transport | None = None) -> int:
    return 0
