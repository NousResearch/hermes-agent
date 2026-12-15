"""One ``gh api graphql`` call and the repository a checkout points at.

``gh`` runs through ``hermes_cli.web_git._gh`` (looked up at call time) so it shares the
review pane's hardened runner and its test seam.
"""

from __future__ import annotations

import json

from hermes_cli import web_git


def repo_slug(cwd: str) -> dict | None:
    ok, out, _err = web_git._gh(cwd, ["repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"])
    owner, _, name = out.strip().partition("/")
    return {"owner": owner, "name": name} if ok and owner and name else None


def gh_graphql(cwd: str, query: str, variables: dict) -> tuple[dict | None, str]:
    """``(data, error)`` of one GraphQL call; GitHub's own error text rides in ``error``."""
    args = ["api", "graphql", "-f", f"query={query}"]
    for key, value in variables.items():
        args += ["-F" if isinstance(value, int) else "-f", f"{key}={value}"]
    ok, out, err = web_git._gh(cwd, args)
    try:
        parsed = json.loads(out or "null")
    except json.JSONDecodeError:
        parsed = None
    errors = [str(e.get("message") or "") for e in (parsed or {}).get("errors") or [] if isinstance(e, dict)]
    error = "; ".join(e for e in errors if e) or ("" if ok else err.strip()[-web_git._GH_ERR_TAIL_CHARS:])
    return (parsed or {}).get("data"), error


def git_unusable(cwd: str) -> bool:
    return not web_git._is_dir(cwd) or web_git._git_argv0_unusable(["git"], cwd=cwd)
