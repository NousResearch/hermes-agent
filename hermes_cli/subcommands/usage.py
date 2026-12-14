"""``hermes usage`` — the account-limits block of the REPL ``/usage`` without starting a session.

Script-friendly Codex / Anthropic / OpenRouter quota view (issue #33094): same fetch and renderer as
``/usage`` (``agent.account_usage``), same credential resolution as a session with no live agent, plus
``--json`` for cron jobs and shell loops. Slim redo of #81819 (@himanusia).
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap


def usage_snapshot_document(snapshot) -> dict:
    """``hermes usage --json`` document. Schema is documented in apps/docs/content/en/reference/cli-commands.md —
    keep the keys stable; extend only by adding keys."""
    return {
        "provider": snapshot.provider,
        "source": snapshot.source,
        "title": snapshot.title,
        "plan": snapshot.plan,
        "fetched_at": snapshot.fetched_at.isoformat(),
        "windows": [
            {
                "label": window.label,
                "used_percent": window.used_percent,
                "resets_at": window.reset_at.isoformat() if window.reset_at else None,
                "detail": window.detail,
            }
            for window in snapshot.windows
        ],
        "details": list(snapshot.details),
        "unavailable_reason": snapshot.unavailable_reason,
    }


def _usage_failure(provider: str, failures: list[BaseException]) -> str:
    """Cause of an empty fetch for the stderr line: the fetch exception when there is one, otherwise
    the missing prerequisite."""
    if failures:
        from agent.account_usage import UsageCredentialUnavailable, describe_fetch_error
        if isinstance(failures[0], UsageCredentialUnavailable):
            return str(failures[0])
        return f"the fetch failed: {describe_fetch_error(failures[0])}"
    from agent.account_usage_cache import has_account_usage
    if not has_account_usage(provider):
        return "the provider has no usage endpoint"
    return "no credential is configured for it"


# Exit code when ``--expect`` no longer matches: distinct from 1 (nothing fetched).
EXIT_PREVIEW_CHANGED = 3
_BILLING_LABELS = {"included": "Plan (included)", "metered": "Per token (API)", "free": "Not billed (local)",
                   "unknown": "Unknown"}


def _route_lines(rows: list, fingerprint: str) -> list[str]:
    from agent.route_billing import at_limit, paid_crossing

    lines = ["", "  Which account pays for each route (resolved locally; no request sent)", "",
             f"  {'Route':<12}{'Provider / model':<44}{'Pays':<20}{'Account':<26}Status"]
    for r in rows:
        label = f"{r.provider or '?'} / {r.model or '?'}"
        account = "same as primary" if r.inherits_primary else (r.account or "—")
        status = "ready" if r.available else "unavailable"
        lines.append(f"  {r.role:<12}{label[:43]:<44}{_BILLING_LABELS[r.billing.value]:<20}{account[:25]:<26}{status}")
        if r.reason:
            lines.append(f"  {'':<12}{r.reason}")
    lines += ["", "  At a plan limit:"]
    # One paragraph per distinct policy, naming every route it covers.
    policies: dict[str, list[str]] = {}
    for r in rows:
        if not r.inherits_primary:
            policies.setdefault(at_limit(r), []).append(r.role)
    for text, roles in policies.items():
        lines += textwrap.wrap(f"{', '.join(roles)}: {text}", 104, initial_indent="    ", subsequent_indent="      ")
    crossing = paid_crossing(rows)
    if crossing is not None:
        lines += textwrap.wrap(f"! A plan limit on the primary moves the turn to {crossing.role} ({crossing.provider} / "
                               f"{crossing.model}), billed per token, without asking.", 104,
                               initial_indent="    ", subsequent_indent="      ")
    lines += ["", f"  Preview {fingerprint}: `hermes usage --routes --expect {fingerprint}` exits "
              f"{EXIT_PREVIEW_CHANGED} once any route, account or billing class changes.", ""]
    return lines


def cmd_usage_routes(args: argparse.Namespace) -> int:
    """``hermes usage --routes [--expect FP] [--json]``: which account pays per route, without a request."""
    from agent.route_billing import build_route_preview, paid_crossing, preview_fingerprint
    from hermes_cli.config import load_config_readonly

    rows = build_route_preview(load_config_readonly())
    fingerprint = preview_fingerprint(rows)
    if getattr(args, "json", False):
        crossing = paid_crossing(rows)
        print(json.dumps({"fingerprint": fingerprint, "routes": [r.document() for r in rows],
                          "paid_crossing": crossing.role if crossing else None}, indent=2))
    else:
        print("\n".join(_route_lines(rows, fingerprint)))
    expected = (getattr(args, "expect", None) or "").strip().lower()
    if expected and expected != fingerprint:
        print(f"Route preview changed: expected {expected}, now {fingerprint}. Review it again before relying on it.",
              file=sys.stderr)
        return EXIT_PREVIEW_CHANGED
    return 0


def cmd_usage(args: argparse.Namespace) -> int:
    """Print the configured (or ``--provider``) account's usage windows; exit 1 when nothing could be fetched."""
    if getattr(args, "routes", False) or getattr(args, "expect", None):
        return cmd_usage_routes(args)
    from agent.account_usage import fetch_account_usage, render_account_usage_lines
    from hermes_cli.runtime_provider import resolve_requested_provider

    provider = resolve_requested_provider(getattr(args, "provider", None))
    # No explicit key: the fetcher resolves the credential exactly as a session without a live agent
    # would (singleton store, then credential pool). On a 401 it refreshes only the pool entry that
    # issued the rejected token, the same entry a session would use; it never adopts anything else.
    failures: list[BaseException] = []
    snapshot = fetch_account_usage(provider, on_error=failures.append)
    if snapshot is None:
        # stdout stays empty on failure (documented); the one stderr line names the cause.
        print(f"No account usage available for provider '{provider}': {_usage_failure(provider, failures)}.",
              file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        print(json.dumps(usage_snapshot_document(snapshot), indent=2))
    else:
        print("\n".join(render_account_usage_lines(snapshot)))
    return 0


def build_usage_parser(subparsers) -> None:
    """Attach the ``usage`` subcommand to ``subparsers``."""
    usage_parser = subparsers.add_parser(
        "usage", help="Show account rate-limit windows (the /usage block) without starting a session",
        description="Fetch the configured provider's account limits (Codex 5h/weekly windows, plan, banked "
                    "resets; Anthropic OAuth windows; OpenRouter credits) — the same block the /usage slash "
                    "command prints — and exit. Exit code 1 when no credential is configured or the fetch fails.",
    )
    usage_parser.add_argument(
        "--provider", default=None, help="Provider to query (default: the configured model provider)")
    usage_parser.add_argument(
        "--json", action="store_true", help="Print one JSON document instead of the human-readable block")
    usage_parser.add_argument(
        "--routes", action="store_true",
        help="Show which account pays for the primary, delegation worker and each fallback (plan, per token, "
             "local or unknown) and what a plan limit does, without sending any request")
    usage_parser.add_argument(
        "--expect", metavar="FINGERPRINT", default=None,
        help=f"With --routes: exit {EXIT_PREVIEW_CHANGED} when the preview no longer matches this fingerprint "
             "(a route, account or billing class changed)")
    usage_parser.set_defaults(func=cmd_usage)
