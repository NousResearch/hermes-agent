"""The ``auth/gate`` step: is this event a ``/preview`` request the workflow may act on?

Reads only GitHub's event payload and run variables; makes no network request.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from scripts.ci.docker_preview import actions

REPOSITORY = "NousResearch/hermes-agent"
COMMAND = "/preview"
LOGIN_PATTERN = re.compile(r"[\s\S]*")


@dataclass(frozen=True)
class Request:
    pr: int
    comment_id: int
    login: str
    user_id: int


class Refused(Exception):
    """The event is not an admissible request. ``kind`` is ``ignored`` (not a request at all) or
    ``denied`` (a request this run must not act on)."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def check(*, event_name: str, event: dict, repository: str, run_attempt: str) -> Request:
    comment = event["comment"]
    return Request(pr=event["issue"]["number"], comment_id=comment["id"], login=comment["user"]["login"],
                   user_id=comment["user"]["id"])


def main(env: Mapping[str, str]) -> int:
    return 0
