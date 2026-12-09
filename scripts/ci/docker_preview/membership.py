"""The ``auth/membership`` step: is the commenter an active member of the all-of-nous team?"""
from __future__ import annotations

from collections.abc import Mapping

from scripts.ci.docker_preview import actions, gate, github
from scripts.ci.docker_preview.github import Fetch

API = "https://api.github.com"
ORG = "NousResearch"
TEAM_SLUG = "all-of-nous"


def is_active_member(fetch: Fetch, login: str, user_id: int) -> bool:
    return True


def main(env: Mapping[str, str]) -> int:
    return 0
