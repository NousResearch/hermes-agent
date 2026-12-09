"""The ``auth/membership`` step: is the commenter an active member of the all-of-nous team?

The organization and team are constants; no environment variable can move the check. The
members token (a GitHub App installation token minted in the same job with ``members: read``)
reads the commenter's user record, whose id must equal the comment author's id (a rename between
the comment and this check cannot borrow another person's membership), then the team membership,
which must be HTTP 200 with ``state == "active"``. Everything else denies, and the public text
never says why (the team's membership is private).
"""
from __future__ import annotations

from collections.abc import Mapping

from scripts.ci.docker_preview import actions, gate, github
from scripts.ci.docker_preview.github import Fetch

API = "https://api.github.com"
ORG = "NousResearch"
TEAM_SLUG = "all-of-nous"


def is_active_member(fetch: Fetch, login: str, user_id: int) -> bool:
    """True only when ``login`` is user ``user_id`` and an active member of the team."""
    try:
        status, user = fetch("GET", f"/users/{login}", None)
        if status != 200 or not isinstance(user, dict):
            return False
        if not gate.positive_int(user.get("id")) or user["id"] != user_id:
            return False
        status, team = fetch("GET", f"/orgs/{ORG}/teams/{TEAM_SLUG}/memberships/{login}", None)
    except Exception:  # noqa: BLE001 - any failure to read is a denial
        return False
    return status == 200 and isinstance(team, dict) and team.get("state") == "active"


def _author(env: Mapping[str, str]) -> tuple[str, int] | None:
    event = gate.read_event(env)
    user = event.get("comment", {}).get("user", {}) if isinstance(event, dict) else {}
    login, user_id = (user.get("login"), user.get("id")) if isinstance(user, dict) else (None, None)
    if not isinstance(login, str) or gate.LOGIN_PATTERN.fullmatch(login) is None or not gate.positive_int(user_id):
        return None
    return login, user_id


def main(env: Mapping[str, str]) -> int:
    author = _author(env)
    token = env.get("MEMBERS_TOKEN", "")
    if author is not None and token and is_active_member(github.http_fetch(API, token), *author):
        print(f"@{author[0]} is authorized to request a preview")
        return 0
    who = f"@{author[0]}'s request" if author is not None else "The request"
    actions.annotate("error", "Preview request not authorized", f"{who} was not authorized")
    return 1
