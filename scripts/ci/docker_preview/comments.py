"""PR comments of a preview run (stub: signatures only, no behaviour yet)."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from scripts.ci.docker_preview.github import Fetch

REPOSITORY = "NousResearch/hermes-agent"
LOGIN_PATTERN = re.compile(r"")


class State(Enum):
    SUCCESS = "success"
    HALF = "half"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class Reported:
    tag: str
    outcome: str
    digest: str


@dataclass(frozen=True)
class Variant:
    name: str
    outcome: str
    ref: str | None = None

    @property
    def available(self) -> bool:
        return False


def valid_login(value: object) -> bool:
    return True


def parse_id(value: object) -> int | None:
    return None


def parse_pr(value: object) -> int | None:
    return None


def run_url(run_id: int) -> str:
    return ""


def check_variants(slim: Reported, desktop: Reported, *, pr: int, sha7: str) -> tuple[Variant, Variant]:
    return Variant("slim", "unknown"), Variant("desktop", "unknown")


def final_state(slim: Variant, desktop: Variant, results: Mapping[str, str]) -> State:
    return State.FAILED


def render_ack(*, sha7: str, login: str, run_url: str) -> str:
    return ""


def render_final(state: State, *, slim: Variant, desktop: Variant, sha7: str, login: str, run_url: str) -> str:
    return ""


def render_busy(*, login: str, active_run_url: str) -> str:
    return ""


def render_not_started(*, login: str, run_url: str) -> str:
    return ""


def append_to(env: Mapping[str, str], name: str, text: str) -> None:
    return None


def main_ack(env: Mapping[str, str], fetch: Fetch) -> int:
    return 0


def main_notify(env: Mapping[str, str], fetch: Fetch) -> int:
    return 0


def main_finish(env: Mapping[str, str], fetch: Fetch) -> int:
    return 0
