"""``hermes usage`` — the account-limits block of the REPL ``/usage`` without starting a session.

Script-friendly Codex / Anthropic / OpenRouter quota view (issue #33094): same fetch and renderer as
``/usage`` (``agent.account_usage``), same credential resolution as a session with no live agent, plus
``--json`` for cron jobs and shell loops. Slim redo of #81819 (@himanusia).
"""

from __future__ import annotations

import argparse
import json
import sys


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


def _codex_login_document(login_id: str, row: dict) -> dict:
    from agent.account_usage import _fetch_codex_account_usage_read_only
    from agent.allowance.route import _pool_grant
    from agent.credential_pool import STATUS_DEAD
    from hermes_cli.auth_codex import DEFAULT_CODEX_BASE_URL, _codex_pool_route_base_url

    token = row.get("access_token")
    unavailable = {"id": login_id, "status": "unavailable", "windows": [], "fetched_at": None}
    # An empty key would trigger normal credential resolution and could select a different login.
    if row.get("last_status") == STATUS_DEAD or not isinstance(token, str) or not token.strip():
        return unavailable
    token = token.strip()
    base = row.get("base_url")
    if base not in (None, "") and (
        not isinstance(base, str) or base.strip().rstrip("/") != DEFAULT_CODEX_BASE_URL
    ):
        return unavailable
    try:
        # Prove the native grant (empty endpoint ID) on this row alone, before applying defaults.
        if not _pool_grant("openai-codex", endpoint="", token=token, row=row):
            return unavailable
        if _codex_pool_route_base_url(base or DEFAULT_CODEX_BASE_URL) != DEFAULT_CODEX_BASE_URL:
            return unavailable
        snapshot = _fetch_codex_account_usage_read_only(base_url=DEFAULT_CODEX_BASE_URL, api_key=token)
    except Exception:  # health: allow BLE001 -- isolate failures; never expose transport details
        return unavailable
    if not snapshot:
        return unavailable
    windows = [w for w in snapshot.windows if w.used_percent is not None and 0 <= w.used_percent <= 100]
    if not windows:
        return unavailable
    return {
        "id": login_id,
        "status": "ok",
        "fetched_at": snapshot.fetched_at.isoformat(),
        "windows": [
            {"label": w.label, "used_percent": w.used_percent, "scope": w.scope,
             "resets_at": w.reset_at.isoformat() if w.reset_at else None}
            for w in windows
        ],
    }


def _cmd_all_logins(args: argparse.Namespace) -> int:
    if args.provider != "openai-codex" or not args.json:
        print("--all-logins requires --provider openai-codex --json", file=sys.stderr)
        return 2
    # load_pool can seed/write credentials; read_credential_pool inherits global logins.
    from hermes_cli.auth import _load_auth_store

    try:
        pool = _load_auth_store().get("credential_pool") or {}
    except OSError:
        print("Cannot read the profile credential pool.", file=sys.stderr)
        return 1
    rows = pool.get(args.provider) if isinstance(pool, dict) else None
    accounts = []
    for row in rows if isinstance(rows, list) else ():
        login_id = row.get("id") if isinstance(row, dict) else None
        if isinstance(login_id, str) and login_id.strip():
            accounts.append(_codex_login_document(login_id, row))
    print(json.dumps({"provider": args.provider, "accounts": accounts}, indent=2))
    return 0 if any(row["status"] == "ok" for row in accounts) else 1


def cmd_usage(args: argparse.Namespace) -> int:
    """Print the configured (or ``--provider``) account's usage windows; exit 1 when nothing could be fetched."""
    if getattr(args, "all_logins", False):
        return _cmd_all_logins(args)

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
        "--all-logins", action="store_true",
        help="Read each profile pool login without refreshing (requires --provider openai-codex --json)")
    usage_parser.set_defaults(func=cmd_usage)
