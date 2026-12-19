"""The PR's submitted reviews with inline comments, plus who is asking. Reads only; the
text is returned as data for the client to quote, never acted on here."""

from __future__ import annotations

from hermes_cli.pr_automation.gh_graphql import gh_graphql, git_unusable, repo_slug

_REVIEW_BODY_MAX = 4000
_REVIEW_COMMENT_MAX = 2000
_REVIEW_COMMENTS_PER_REVIEW = 30
_REVIEWS_READ = 50

_FEEDBACK_QUERY = f"""query($owner: String!, $name: String!, $number: Int!) {{
  viewer {{ login }}
  repository(owner: $owner, name: $name) {{
    pullRequest(number: $number) {{
      number url state headRefOid baseRefOid baseRefName
      reviews(last: {_REVIEWS_READ}) {{
        nodes {{
          id state body submittedAt authorAssociation
          author {{ __typename login }}
          commit {{ oid }}
          comments(first: {_REVIEW_COMMENTS_PER_REVIEW}) {{ nodes {{ path line body }} }}
        }}
      }}
    }}
  }}
}}"""

NOT_READY_FEEDBACK = {"ghReady": False, "pr": None, "reviews": [], "viewer": ""}


def _clip(text, limit: int) -> str:
    value = str(text or "")
    return f"{value[:limit]}…" if len(value) > limit else value


def _review_payload(node: dict) -> dict:
    comments = ((node.get("comments") or {}).get("nodes") or [])
    return {
        "association": str(node.get("authorAssociation") or "NONE"),
        "author": str((node.get("author") or {}).get("login") or ""),
        "authorKind": str((node.get("author") or {}).get("__typename") or ""),
        "body": _clip(node.get("body"), _REVIEW_BODY_MAX),
        "comments": [{"body": _clip(c.get("body"), _REVIEW_COMMENT_MAX),
                      "line": c.get("line") if isinstance(c.get("line"), int) else None,
                      "path": str(c.get("path") or "")} for c in comments if c],
        "commitSha": str((node.get("commit") or {}).get("oid") or ""),
        "id": str(node.get("id")),
        "state": str(node.get("state") or ""),
        "submittedAt": str(node.get("submittedAt") or ""),
    }


def review_feedback(cwd: str, number: int) -> dict:
    if not number or git_unusable(cwd):
        return NOT_READY_FEEDBACK
    slug = repo_slug(cwd)
    if not slug:
        return NOT_READY_FEEDBACK
    data, _err = gh_graphql(cwd, _FEEDBACK_QUERY, {**slug, "number": int(number)})
    pr = ((data or {}).get("repository") or {}).get("pullRequest")
    if not pr:
        return NOT_READY_FEEDBACK
    return {
        "ghReady": True,
        "pr": {"baseRef": str(pr.get("baseRefName") or ""), "baseSha": str(pr.get("baseRefOid") or ""),
               "headSha": str(pr.get("headRefOid") or ""), "number": int(pr.get("number") or number),
               "repo": f"{slug['owner']}/{slug['name']}",
               "state": str(pr.get("state") or ""), "url": str(pr.get("url") or "")},
        "reviews": [_review_payload(n) for n in ((pr.get("reviews") or {}).get("nodes") or []) if n and n.get("id")],
        "viewer": str(((data or {}).get("viewer") or {}).get("login") or ""),
    }
