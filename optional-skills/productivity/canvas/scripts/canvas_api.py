#!/usr/bin/env python3
"""Canvas LMS API CLI for Hermes Agent.

A thin CLI wrapper around the Canvas REST API.
Authenticates using a personal access token from environment variables.

Usage:
  python canvas_api.py list_courses [--per-page N] [--enrollment-state STATE]
  python canvas_api.py list_assignments COURSE_ID [--per-page N] [--order-by FIELD]
"""

import argparse
import json
import os
import sys
from urllib.parse import urlsplit

import requests

CANVAS_API_TOKEN = os.environ.get("CANVAS_API_TOKEN", "")
CANVAS_BASE_URL = os.environ.get("CANVAS_BASE_URL", "").rstrip("/")


def _check_config():
    """Validate required environment variables are set."""
    missing = []
    if not CANVAS_API_TOKEN:
        missing.append("CANVAS_API_TOKEN")
    if not CANVAS_BASE_URL:
        missing.append("CANVAS_BASE_URL")
    if missing:
        hermes_env = os.path.join(
            os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes")), ".env"
        )
        print(
            f"Missing required environment variables: {', '.join(missing)}\n"
            f"Set them in {hermes_env} or export them in your shell.\n"
            "See the canvas skill SKILL.md for setup instructions.",
            file=sys.stderr,
        )
        sys.exit(1)


def _headers():
    return {"Authorization": f"Bearer {CANVAS_API_TOKEN}"}


def _origin(prepared_url: str):
    """(scheme, host, port) a request URL prepared by ``requests`` goes to, default port filled in.

    Only for prepared URLs: the token is judged by the address ``requests`` connects to, which
    can differ from what the link text reads as before ``requests`` normalizes it."""
    parts = urlsplit(prepared_url)
    return parts.scheme, parts.hostname, parts.port or {"http": 80, "https": 443}.get(parts.scheme)


def _prepare(session, url, params=None):
    """The request for ``url`` exactly as ``session`` sends it, and the origin it goes to."""
    request = session.prepare_request(requests.Request("GET", url, headers=_headers(), params=params))
    return request, _origin(request.url)


def _send(session, request):
    """Send ``request`` unchanged, with the environment's proxy and TLS settings (as ``requests.get``)."""
    settings = session.merge_environment_settings(request.url, {}, None, None, None)
    return session.send(request, timeout=30, **settings)


def _next_link(resp):
    found = None
    for part in resp.headers.get("Link", "").split(","):
        if 'rel="next"' in part:
            found = part.split(";")[0].strip().strip("<>")
    return found


def _paginated_get(url, params=None, max_items=200):
    """Fetch all pages up to max_items, following Canvas Link headers.

    A ``rel="next"`` URL is followed only when it stays on the configured Canvas
    origin, so a compromised/misconfigured base can never point pagination at an
    attacker host and receive the bearer token."""
    results = []
    with requests.Session() as session:
        request, origin = _prepare(session, url, params)
        resp = _send(session, request)
    allowed = {origin}
    while True:
        resp.raise_for_status()
        results.extend(resp.json())
        # A server that redirects http to https answers with https links. requests kept the token
        # on that redirect only for the same host on the default ports; follow it that far.
        if origin[0::2] == ("http", 80) and _origin(resp.url) == ("https", origin[1], 443):
            allowed.add(_origin(resp.url))
        candidate = _next_link(resp)
        if candidate is None or len(results) >= max_items:
            break
        with requests.Session() as session:  # one per page, as requests.get() does
            try:
                request, target = _prepare(session, candidate)  # params are in the Link URL
            except ValueError:  # includes the URL errors of requests
                target = None
            if target not in allowed:
                # Say so: a silently shorter list reads as "that is everything".
                if target and target[1]:
                    port = f":{target[2]}" if target[2] else ""
                    where = f"is on {target[0]}://{target[1]}{port}, not on {CANVAS_BASE_URL}"
                    advice = "; set CANVAS_BASE_URL to the address Canvas itself uses."
                else:
                    where, advice = "has an address that cannot be requested", "."
                print(f"Stopped paging: the next page {where}. Results are incomplete{advice}", file=sys.stderr)
                break
            resp = _send(session, request)
    return results[:max_items]


# =========================================================================
# Commands
# =========================================================================


def list_courses(args):
    """List enrolled courses."""
    _check_config()
    url = f"{CANVAS_BASE_URL}/api/v1/courses"
    params = {"per_page": args.per_page}
    if args.enrollment_state:
        params["enrollment_state"] = args.enrollment_state
    try:
        courses = _paginated_get(url, params)
    except requests.HTTPError as e:
        print(f"API error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)
    output = [
        {
            "id": c["id"],
            "name": c.get("name", ""),
            "course_code": c.get("course_code", ""),
            "enrollment_term_id": c.get("enrollment_term_id"),
            "start_at": c.get("start_at"),
            "end_at": c.get("end_at"),
            "workflow_state": c.get("workflow_state", ""),
        }
        for c in courses
    ]
    print(json.dumps(output, indent=2))


def list_assignments(args):
    """List assignments for a course."""
    _check_config()
    url = f"{CANVAS_BASE_URL}/api/v1/courses/{args.course_id}/assignments"
    params = {"per_page": args.per_page}
    if args.order_by:
        params["order_by"] = args.order_by
    try:
        assignments = _paginated_get(url, params)
    except requests.HTTPError as e:
        print(f"API error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)
    output = [
        {
            "id": a["id"],
            "name": a.get("name", ""),
            "description": (a.get("description") or "")[:500],
            "due_at": a.get("due_at"),
            "points_possible": a.get("points_possible"),
            "submission_types": a.get("submission_types", []),
            "html_url": a.get("html_url", ""),
            "course_id": a.get("course_id"),
        }
        for a in assignments
    ]
    print(json.dumps(output, indent=2))


# =========================================================================
# CLI parser
# =========================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Canvas LMS API CLI for Hermes Agent"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- list_courses ---
    p = sub.add_parser("list_courses", help="List enrolled courses")
    p.add_argument("--per-page", type=int, default=50, help="Results per page (default 50)")
    p.add_argument(
        "--enrollment-state",
        default="",
        help="Filter by enrollment state (active, invited_or_pending, completed)",
    )
    p.set_defaults(func=list_courses)

    # --- list_assignments ---
    p = sub.add_parser("list_assignments", help="List assignments for a course")
    p.add_argument("course_id", help="Canvas course ID")
    p.add_argument("--per-page", type=int, default=50, help="Results per page (default 50)")
    p.add_argument(
        "--order-by",
        default="",
        help="Order by field (due_at, name, position)",
    )
    p.set_defaults(func=list_assignments)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
