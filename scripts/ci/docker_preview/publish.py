"""The ``publish/publish`` step: write-once copy of validated archives to the preview registry."""
from __future__ import annotations

from collections.abc import Callable, Mapping

from scripts.ci.docker_preview import registry

DESTINATION = f"docker://{registry.REGISTRY_HOST}/{registry.REPOSITORY}"
VARIANTS = ("slim", "desktop")

# (argv, stdin bytes, child environment) -> (exit code, output)
Commands = Callable[[list[str], bytes | None, Mapping[str, str]], tuple[int, str]]


def run_command(argv: list[str], stdin: bytes | None, env: Mapping[str, str]) -> tuple[int, str]:
    return 0, ""


def main(env: Mapping[str, str], *, run: Commands = run_command, transport: registry.Transport | None = None,
         fetch=None, free_bytes: Callable[[str], int] | None = None) -> int:
    return 0
