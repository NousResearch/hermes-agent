"""One active preview per pull request (stub: signatures only, no behaviour yet)."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from scripts.ci.docker_preview.github import Fetch

RUN_NAME_FORMAT = ""
ADMIT_JOB_FORMAT = ""


@dataclass(frozen=True)
class Decision:
    kind: str
    active_run_id: int | None = None
    detail: str = ""


def decide(*, pr: int, run_id: int, fetch: Fetch, clock: Callable[[], float]) -> Decision:
    return Decision("proceed")


def main(env: Mapping[str, str], fetch: Fetch, clock: Callable[[], float]) -> int:
    return 0
