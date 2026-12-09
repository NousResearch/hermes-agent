"""The ``report`` and ``verdict`` steps: the run's machine-readable result and its conclusion."""
from __future__ import annotations

from collections.abc import Mapping


def build_result(env: Mapping[str, str]) -> dict:
    def variant(name: str) -> dict:
        upper = name.upper()
        return {"tag": env.get(f"{upper}_TAG"), "ref": None, "outcome": env.get(f"{upper}_OUTCOME"),
                "digest": env.get(f"{upper}_DIGEST"), "detail": env.get(f"{upper}_DETAIL")}

    return {
        "schema": 1, "status": None, "repository": None, "pr": env.get("PR"), "headSha": env.get("HEAD_SHA"),
        "headRepo": env.get("HEAD_REPO"),
        "request": {"commentId": env.get("COMMENT_ID"), "login": env.get("REQUESTER_LOGIN"),
                    "userId": env.get("REQUESTER_ID"), "authorized": None},
        "base": env.get("BASE"), "version": env.get("VERSION"), "registry": None, "imageRepository": None,
        "platform": None, "variants": {"slim": variant("slim"), "desktop": variant("desktop")}, "jobs": {},
        "admission": {"decision": env.get("DECISION"), "activeRunId": env.get("ACTIVE_RUN_ID")},
        "comment": {"ackCommentId": env.get("ACK_COMMENT_ID")},
        "run": {"workflowSha": env.get("GITHUB_WORKFLOW_SHA")}, "error": None,
    }


def main(env: Mapping[str, str]) -> int:
    return 0


def verdict(env: Mapping[str, str]) -> int:
    return 0
