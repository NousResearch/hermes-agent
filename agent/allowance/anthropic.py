"""Anthropic catalog selection: preview the inference route, never choose another login for usage."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hermes_cli.config_store import without_config_backups

if TYPE_CHECKING:
    from agent.credential_pool import PooledCredential


@without_config_backups()
def anthropic_usage_rows() -> list[PooledCredential]:
    """Hydrate a detached snapshot, without load_pool's grant healing, writes or counters."""
    from agent.credential_pool import PooledCredential, hydrate_pool_rows
    from hermes_cli.auth import read_credential_pool

    raw = read_credential_pool("anthropic")
    entries = [PooledCredential.from_dict("anthropic", payload) for payload in raw]
    hydrate_pool_rows("anthropic", entries, {row["id"] for row in raw if row.get("id")})
    return sorted(entries, key=lambda entry: entry.priority)


@without_config_backups()
def anthropic_usage_token(rows: list[PooledCredential] | None = None, *, refresh: bool = False) -> str | None:
    """Preview the pool FIRST, including API keys, then the native runtime fallback.

    A provider-wide reading has no model or session cursor. Don't speculate about a
    rotating pool, a model-specific bench, a different endpoint or an impending refresh.
    Only the fetch worker may renew an expired Claude Code credential.
    """
    from agent import anthropic_credentials as auth
    from agent.credential_pool import STRATEGY_FILL_FIRST, _load_config_safe, get_pool_strategy
    from agent.credential_pool_model_cooldowns import model_cooldown_until
    from agent.credential_pool_plugin import plugin_row_is_expiring
    from agent.credential_pool_selection import eligible_pool_entries, pick_pool_entry
    from hermes_cli.auth_oauth_grants import anthropic_heal_pending
    from hermes_cli.runtime_provider import anthropic_catalog_route
    from hermes_cli.runtime_provider_custom import owned_config_url_credential

    model = (_load_config_safe() or {}).get("model")
    model = model if isinstance(model, dict) else {}
    route = anthropic_catalog_route(model)
    if route["base_url"] and owned_config_url_credential(route["base_url"], model, "anthropic", declaration_only=True)[0]:
        return None
    if route["api_key"] or not auth.is_native_anthropic_host(route["base_url"]) or anthropic_heal_pending():
        return None

    def claude_token(creds):
        return auth._resolve_claude_code_token_from_credentials(creds, refresh=refresh) if creds else None

    entries = anthropic_usage_rows() if rows is None else rows
    if any(model_cooldown_until(row, model) for row in entries for model in (row.model_cooldowns or {})):
        return None
    available = eligible_pool_entries(entries)
    strategy = get_pool_strategy("anthropic")
    if len(available) > 1 and strategy != STRATEGY_FILL_FIRST:
        return None
    if not available:
        # Don't revive a benched login via a second source when the entire pool is unavailable.
        if not entries:
            return auth.select_anthropic_fallback(lambda: None, claude_token)
        # Account-level exhaustion (e.g. a 5h/weekly 429 on the pool's own OAuth row) hides rows from
        # eligible_pool_entries, yet the same bearer still reads /api/oauth/usage. Only deterministic
        # strategy with no model-scoped cooldowns so we never guess among accounts. Never write pool state.
        # Cached identity lookups (refresh=False) keep returning None here so `_login_id` stays
        # ambiguous and never masks another login's cached usage; only live fetches use this.
        if not refresh or strategy != STRATEGY_FILL_FIRST or any(row.model_cooldowns for row in entries):
            return None
        from agent.credential_pool import AUTH_TYPE_OAUTH, STATUS_DEAD
        for row in sorted(entries, key=lambda r: r.priority):
            if (
                row.last_status != STATUS_DEAD
                and row.auth_type == AUTH_TYPE_OAUTH
                and (row.runtime_api_key or "").strip()
                and auth.is_native_anthropic_host(row.runtime_base_url)
                and not auth.entry_rotation_is_spent(row)
                and (refresh or not plugin_row_is_expiring(row, unreadable=True))
            ):
                return row.runtime_api_key
        return None
    entry = pick_pool_entry(available, strategy)
    if not auth.is_native_anthropic_host(entry.runtime_base_url) or auth.entry_rotation_is_spent(entry):
        return None
    if entry.source == "claude_code":
        if not refresh and plugin_row_is_expiring(entry, unreadable=True):
            return None
        creds = auth.read_claude_code_credentials()
        if not creds or creds.get("accessToken") != entry.access_token:
            return None
        return claude_token(creds)
    # An explicit usage request can still try a near-expiry PKCE token and renew
    # that exact grant on 401. A cache lookup must never initiate that exchange.
    if not refresh and plugin_row_is_expiring(entry, unreadable=True):
        return None
    return entry.runtime_api_key


def resolve_anthropic_usage_token() -> str | None:
    return anthropic_usage_token(refresh=True)
