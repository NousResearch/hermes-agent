"""``hermes fallback`` subcommand parser."""

from __future__ import annotations


def _cmd_fallback(args):
    from hermes_cli.fallback_cmd import cmd_fallback

    return cmd_fallback(args)


def build_fallback_parser(subparsers) -> None:
    """Attach the ``fallback`` subcommand to ``subparsers``."""
    from hermes_cli.subcommands._shared import add_json_flag

    fallback_parser = subparsers.add_parser(
        "fallback", help="Manage fallback providers (tried when the primary model fails)",
        description="Manage the fallback provider chain.  Fallback providers are tried "
            "in order when the primary model fails with rate-limit, overload, or "
            "connection errors.  See: "
            "https://hermes-agent.nousresearch.com/docs/user-guide/features/fallback-providers")
    fallback_subparsers = fallback_parser.add_subparsers(dest="fallback_command")
    fallback_subparsers.add_parser(
        "list", aliases=["ls"], help="Show the current fallback chain (default when no subcommand)")
    fallback_subparsers.add_parser(
        "add",
        help="Pick a provider + model (same picker as `hermes model`) and append to the chain")
    fallback_subparsers.add_parser(
        "remove", aliases=["rm"], help="Pick an entry to delete from the chain")
    fallback_subparsers.add_parser("clear", help="Remove all fallback entries")
    check = fallback_subparsers.add_parser(
        "check", help="Check each fallback entry is usable, without starting an agent session (exit 1 if not)")
    check.add_argument("--live", action="store_true",
                       help="Also send one minimal inference request per entry (on that entry's own provider/model)")
    add_json_flag(check, "Print the results as JSON")

    heuristics = fallback_subparsers.add_parser(
        "heuristics", aliases=["heuristic"],
        help="Enable, disable, or inspect dynamic fallback heuristics (disabled by default)")
    heuristics.add_argument(
        "heuristics_action", nargs="?", choices=["on", "off", "status", "enable", "disable"],
        help="Toggle fallback heuristics on or off (omit to inspect status)")

    resolve = fallback_subparsers.add_parser(
        "resolve",
        help="Preview candidate models matched by heuristic criteria without running inference")
    resolve.add_argument("--criteria", "--heuristic", dest="criteria",
                         help="Shorthand heuristic string (e.g. free, largest_free, cheapest, paid_fallback)")
    resolve.add_argument("--provider", help="Target provider (e.g. nous, openrouter, anthropic, auto)")
    resolve.add_argument("--providers", help="Comma-separated list of target providers (or auto/existing)")
    resolve.add_argument("--exclude-providers", dest="exclude_providers",
                         help="Comma-separated list of providers to exclude")
    resolve.add_argument("--exclude-models", dest="exclude_models",
                         help="Comma-separated list of model IDs or globs to exclude")
    resolve.add_argument("--sort-by", dest="sort_by",
                         help="Ranking strategy (largest_parameter_count, greatest_context, smallest, "
                              "latest, latest_flash, cheapest, provider_preference)")
    resolve.add_argument("--min-context", dest="min_context", help="Minimum context window (e.g. 128k, 200000)")
    resolve.add_argument("--max-context", dest="max_context", help="Maximum context window (e.g. 256k)")
    resolve.add_argument("--min-params", dest="min_params", help="Minimum parameter count (e.g. 30b)")
    resolve.add_argument("--max-params", dest="max_params", help="Maximum parameter count (e.g. 120b)")
    resolve.add_argument("--free-only", dest="free_only", action="store_true", help="Only match free models")
    resolve.add_argument("--paid-only", dest="paid_only", action="store_true", help="Only match paid models")
    resolve.add_argument("--max-cost", dest="max_cost",
                         help="Maximum blended cost per 1M tokens in USD (e.g. 5, $2.5/m)")
    resolve.add_argument("--one-per-provider", dest="one_per_provider", action="store_true", default=None,
                         help="Keep at most one top candidate per provider")
    resolve.add_argument("--no-one-per-provider", dest="one_per_provider", action="store_false",
                         help="Allow multiple candidates from the same provider")
    resolve.add_argument("--exclude-primary-provider", dest="exclude_primary_provider", action="store_true",
                         help="Exclude the configured primary provider (cross-provider quota failover)")
    resolve.add_argument("--vendor", help="Filter by model vendor/lab (e.g. google, qwen, anthropic)")
    resolve.add_argument("--filter", dest="name_filter", help="Substring or glob filter on model ID/name")
    resolve.add_argument("--no-require-tools", dest="require_tools", action="store_false", default=None,
                         help="Include models without verified tool-calling support")
    resolve.add_argument("--max-candidates", dest="max_candidates", type=int,
                         help="Maximum candidates to return (default: 3)")
    resolve.add_argument("--refresh", action="store_true", help="Force refresh cached provider catalogs")
    add_json_flag(resolve, "Print resolved candidates as JSON")

    fallback_parser.set_defaults(func=_cmd_fallback)
