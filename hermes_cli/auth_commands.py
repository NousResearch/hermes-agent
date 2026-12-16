"""Credential-pool auth subcommands."""

from __future__ import annotations
from pm import install_hint
from hermes_cli.cli_output import line_input

import math
import sys
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable
import uuid

import httpx

from agent.credential_pool import (
    AUTH_TYPE_API_KEY, AUTH_TYPE_OAUTH, CUSTOM_POOL_PREFIX, SOURCE_MANUAL,
    SOURCE_MANUAL_DEVICE_CODE, STATUS_DEAD, STATUS_EXHAUSTED, STRATEGY_FILL_FIRST, STRATEGY_ROUND_ROBIN,
    STRATEGY_RANDOM, STRATEGY_LEAST_USED, PooledCredential, _codex_principal_identity,
    _exhausted_until, _normalize_custom_pool_name, get_pool_strategy, label_from_token, list_custom_pool_providers,
    load_pool)
from agent.credential_pool_admin import CredentialNotSavedError
import hermes_cli.auth as auth_mod
from hermes_cli.auth import PROVIDER_REGISTRY
from hermes_cli.auth_error_copy import SignInCopyError, sign_in_failure_lines
from hermes_cli.auth_plugin_providers import (
    canonical_registry_rows, dispatch_plugin_auth, is_refreshable_oauth_provider, plugin_missing_auth_handler_error)
from hermes_constants import OPENROUTER_BASE_URL
from hermes_cli.secret_prompt import masked_secret_prompt


# Providers that support OAuth login in addition to API keys.
_OAUTH_CAPABLE_PROVIDERS = {"anthropic", "nous", "openai-codex", "xai-oauth", "qwen-oauth", "minimax-oauth", "openrouter"}
# ...and default to it when ``--type`` is omitted. OpenRouter stays API-key-first: the documented
# ``hermes auth add openrouter --api-key sk-or-...`` must keep working with no ``--type``.
_OAUTH_DEFAULT_PROVIDERS = _OAUTH_CAPABLE_PROVIDERS - {"openrouter"}
# Providers whose sibling CLI login Hermes may borrow (``auth.adopt_external_logins``).
EXTERNAL_LOGIN_PROVIDERS = {"anthropic", "openai-codex"}


def _get_custom_provider_entries() -> list[dict]:
    """Return configured provider entries with legacy and canonical pool IDs."""
    try:
        from hermes_cli.config import get_compatible_custom_providers, load_config
        config = load_config()
    except Exception:
        return []
    result: list[dict] = []
    for entry in get_compatible_custom_providers(config):
        name = entry.get("name") if isinstance(entry, dict) else None
        if isinstance(name, str) and name.strip():
            result.append({
                **entry, "name": name.strip(),
                "pool_key": f"{CUSTOM_POOL_PREFIX}{_normalize_custom_pool_name(name)}",
                "provider_key": str(entry.get("provider_key", "") or "").strip()})
    return result


def _raw_provider_entries() -> list[dict]:
    """Enabled ``providers:`` entries pre-deduplication, with durable and legacy pool IDs."""
    try:
        from hermes_cli.config import load_config
        from hermes_cli.config_providers import providers_dict_to_custom_providers
        config = load_config()
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        return []
    result: list[dict] = []
    providers_map = config.get("providers") if isinstance(config, dict) else None
    for entry in providers_dict_to_custom_providers(providers_map):
        name = entry.get("name") if isinstance(entry, dict) else None
        if isinstance(name, str) and name.strip():
            result.append({
                **entry, "name": name.strip(),
                "pool_key": f"{CUSTOM_POOL_PREFIX}{_normalize_custom_pool_name(name)}",
                "provider_key": str(entry.get("provider_key", "") or "").strip()})
    return result


def _configured_provider_entry(provider: str) -> dict | None:
    """Resolve a canonical ``providers.<key>`` entry (raw ``providers:`` first, pre-dedup)."""
    normalized = (provider or "").strip().lower()
    if not normalized or normalized.startswith(CUSTOM_POOL_PREFIX):
        return None
    for entries in (_raw_provider_entries(), _get_custom_provider_entries()):
        hit = next((e for e in entries if e["provider_key"].lower() == normalized), None)
        if hit is not None:
            return hit
    return None


def _resolve_custom_provider_input(raw: str) -> str | None:
    """Resolve legacy names and keyed providers to their credential-pool ID.
    Checks exact ``provider_key`` across raw ``providers:`` (pre-dedup) and compatible entries
    before falling back to display ``name``, keeping ambiguous/shared display names on
    ``custom:<name>``."""
    normalized = (raw or "").strip().lower().replace(" ", "-")
    if not normalized:
        return None
    if normalized.startswith(CUSTOM_POOL_PREFIX):
        return normalized
    compat_entries = _get_custom_provider_entries()
    for entries in (_raw_provider_entries(), compat_entries):
        for entry in entries:
            # ``providers:`` entries already have a durable runtime slug; keep credentials under it
            # instead of leaking the legacy ``custom:`` identity into auth.json and discovery.
            provider_key = entry["provider_key"].lower()
            if provider_key and provider_key == normalized:
                return provider_key
    name_matches = [entry for entry in compat_entries if _normalize_custom_pool_name(entry["name"]) == normalized]
    if not name_matches:
        return None
    pool_key = name_matches[0]["pool_key"]
    from agent.custom_entry_pool import custom_pool_is_shared
    if len(name_matches) > 1 or custom_pool_is_shared(pool_key):
        return pool_key
    return name_matches[0]["provider_key"].lower() or pool_key


_PROVIDER_ALIASES = {
    "or": "openrouter", "open-router": "openrouter", "grok-oauth": "xai-oauth",
    "xai-oauth": "xai-oauth", "x-ai-oauth": "xai-oauth", "xai-grok-oauth": "xai-oauth"}


def _builtin_provider_id(normalized: str) -> str | None:
    """The built-in provider id a name or alias spells, or None (aliases of generic ``custom`` excluded)."""
    candidate = _PROVIDER_ALIASES.get(normalized) or auth_mod._plugin_aliases().get(normalized) or normalized
    return candidate if candidate == "openrouter" or auth_mod.is_known_auth_provider(candidate) else None


def _normalize_provider(provider: str) -> str:
    # Built-in ids win: a custom provider named "Anthropic" must not retarget `auth logout anthropic`
    # or `auth remove fireworks` onto `custom:<name>`; `custom:<name>` stays the explicit spelling.
    normalized = (provider or "").strip().lower()
    return (_builtin_provider_id(normalized) or _resolve_custom_provider_input(normalized)
            or auth_mod._plugin_aliases().get(normalized) or normalized)


def _typed_provider(provider: str, *, listed: bool = False) -> str:
    """Resolve the provider a user typed; say so when a built-in shadows a custom provider of that name.

    The built-in wins (see ``_normalize_provider``), so a key meant for a proxy named ``OpenRouter``
    would silently go to openrouter.ai; the hint names the ``custom:`` spelling that reaches it."""
    target = _resolve_listed_pool(provider) if listed else _normalize_provider(provider)
    normalized = (provider or "").strip().lower()
    builtin = _builtin_provider_id(normalized)
    custom = _resolve_custom_provider_input(normalized) if builtin else None
    if not custom or target in (custom, ""):
        return target
    # A `providers:` key that is itself a built-in alias (`or`) can't be typed, but the runtime also reads
    # that entry's legacy `custom:<name>` pool, which `auth add custom:<name>` writes.
    if (keyed := _configured_provider_entry(custom)) and _normalize_provider(custom) != custom:
        custom = keyed["pool_key"]
    print(f'note: "{provider.strip()}" is the built-in {target} provider; use {custom} for the custom provider '
          f'of the same name.', file=sys.stderr)
    return target


def _stored_pool_keys() -> list[str]:
    """Credential-pool keys holding rows in auth.json: the names `auth list` displays."""
    credential_pool = auth_mod._load_auth_store().get("credential_pool")
    if not isinstance(credential_pool, dict):
        return []
    return [key for key, rows in credential_pool.items() if isinstance(rows, list) and rows]


def _resolve_listed_pool(provider: str) -> str:
    """Keep an exact stored pool addressable before resolving provider aliases.

    Pool edits (remove, reset, priority, refresh) act on the pool `auth list` displayed under that name;
    normalizing first retargets an alias-named pool onto the canonical provider's rows."""
    raw_provider = (provider or "").strip()
    wanted = raw_provider.casefold()
    exact = next((key for key in _stored_pool_keys() if key.casefold() == wanted), None)
    return exact or _normalize_provider(raw_provider)


def _migrate_legacy_custom_pool_key(provider: str, legacy_key: str) -> None:
    """Move a keyed provider's old ``custom:`` pool into its runtime slug (never a shared pool)."""
    from agent.custom_entry_pool import custom_pool_is_shared
    if custom_pool_is_shared(legacy_key):
        return
    with auth_mod._auth_store_lock():
        auth_store = auth_mod._load_auth_store()
        credential_pool = auth_store.get("credential_pool")
        if not isinstance(credential_pool, dict):
            return
        legacy_entries = credential_pool.get(legacy_key)
        if not isinstance(legacy_entries, list) or not legacy_entries:
            return
        current_entries = credential_pool.get(provider)
        merged = list(current_entries) if isinstance(current_entries, list) else []
        known_ids = {e.get("id") for e in merged if isinstance(e, dict) and e.get("id")}
        for entry in legacy_entries:
            entry_id = entry.get("id") if isinstance(entry, dict) else None
            if not entry_id or entry_id not in known_ids:
                merged.append(entry)
                if entry_id:
                    known_ids.add(entry_id)
        credential_pool[provider] = merged
        del credential_pool[legacy_key]
        auth_mod._save_auth_store(auth_store)
    try:
        from hermes_cli.models import clear_provider_models_cache
        clear_provider_models_cache(legacy_key)
    except Exception:
        pass


def _provider_base_url(provider: str) -> str:
    if provider == "openrouter":
        # A providers.openrouter proxy entry is what the name means: a key added now is the proxy's.
        return str((_configured_provider_entry(provider) or {}).get("base_url") or "").strip() or OPENROUTER_BASE_URL
    if provider.startswith(CUSTOM_POOL_PREFIX):
        from agent.credential_pool import _get_custom_provider_config
        return str((_get_custom_provider_config(provider) or {}).get("base_url") or "").strip()
    configured = _configured_provider_entry(provider)
    if configured is not None:
        return str(configured.get("base_url") or "").strip()
    pconfig = PROVIDER_REGISTRY.get(provider)
    return pconfig.inference_base_url if pconfig else ""


def _is_known_provider(provider: str, configured_provider: dict | None) -> bool:
    return (provider in PROVIDER_REGISTRY or provider == "openrouter"
            or provider.startswith(CUSTOM_POOL_PREFIX) or configured_provider is not None)


def _unknown_provider_exit(provider: str) -> SystemExit:
    """Did-you-mean over the known provider ids plus the two commands that list/pick them."""
    import difflib
    known = sorted({pid for pid, _ in canonical_registry_rows()} | {"openrouter"}
                   | {entry["name"] for entry in _get_custom_provider_entries()})
    from hermes_cli.left_core_migration import provider_install_hint
    if moved := provider_install_hint(provider):
        return SystemExit(f"Unknown provider '{provider}'. {moved}")
    close = difflib.get_close_matches(provider, known, n=3, cutoff=0.5)
    hint = f" Did you mean {', '.join(close)}?" if close else ""
    return SystemExit(
        f"Unknown provider '{provider}'.{hint} Run `hermes auth` to see the provider list, or "
        "`hermes model` to pick one interactively.")


def _display_source(source: str) -> str:
    return source.split(":", 1)[1] if source.startswith("manual:") else source


def _format_wait(seconds: float) -> str:
    """``3h 2m`` / ``364d 23h``: the two largest units, the way the exhausted status prints a wait."""
    remaining = max(0, math.ceil(seconds))
    minutes, secs = divmod(remaining, 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    parts = [(days, "d"), (hours, "h"), (minutes, "m"), (secs, "s")]
    first = next(i for i, (value, _) in enumerate(parts) if value or i == 3)
    return " ".join(f"{value}{unit}" for value, unit in parts[first:first + 2])


def _active_model_cooldowns(entry) -> list[tuple[str, float]]:
    """``(model, seconds left)`` for every model-scoped cooldown still in force on *entry*, soonest first.

    A per-model 429 or a Codex plan-entitlement 400 benches the credential for that model only and
    leaves ``last_status`` alone, so the exhausted column prints nothing for it — while selection
    refuses the credential for that model (and for any unscoped caller) until it expires or
    ``hermes auth reset`` clears it. The entitlement case lasts a year (#71970)."""
    now = time.time()
    cooldowns = getattr(entry, "model_cooldowns", None) or {}
    active = [(str(model), float(until) - now) for model, until in cooldowns.items()
              if isinstance(until, (int, float)) and until > now]
    return sorted(active, key=lambda item: item[1])


# (label, show_retry_window, http codes, reason substrings, message substrings) — first match wins.
_EXHAUSTED_CLASSES = (
    ("rate-limited", True, {429},
     ("rate_limit", "usage_limit", "quota", "exhausted"),
     ("rate limit", "usage limit", "quota", "too many requests")),
    ("auth failed", False, {401, 403},
     ("invalid_token", "invalid_grant", "unauthorized", "forbidden", "auth"),
     ("unauthorized", "forbidden", "expired", "revoked", "invalid token", "authentication")))


def _classify_exhausted_status(entry) -> tuple[str, bool]:
    code = getattr(entry, "last_error_code", None)
    reason = str(getattr(entry, "last_error_reason", "") or "").strip().lower()
    message = str(getattr(entry, "last_error_message", "") or "").strip().lower()
    for label, retry_window, codes, reason_tokens, message_tokens in _EXHAUSTED_CLASSES:
        if (code in codes or any(t in reason for t in reason_tokens)
                or any(t in message for t in message_tokens)):
            return label, retry_window
    return "exhausted", True


def _format_exhausted_status(entry) -> str:
    if entry.last_status == STATUS_DEAD:
        # A dead row has left rotation for good: say so, or the list reads as healthy while every request skips it.
        reason = str(getattr(entry, "last_error_reason", "") or "").strip()
        return f" signed out{f' {reason}' if reason else ''} (left rotation; sign in again)"
    if entry.last_status != STATUS_EXHAUSTED:
        return ""
    label, show_retry_window = _classify_exhausted_status(entry)
    reason = getattr(entry, "last_error_reason", None)
    reason_text = f" {reason}" if isinstance(reason, str) and reason.strip() else ""
    code = f" ({entry.last_error_code})" if entry.last_error_code else ""
    head = f" {label}{reason_text}{code}"
    if not show_retry_window:
        return f"{head} (re-auth may be required)"
    exhausted_until = _exhausted_until(entry)
    if exhausted_until is None:
        return head
    remaining = max(0, math.ceil(exhausted_until - time.time()))
    if remaining <= 0:
        return f"{head} (ready to retry)"
    return f"{head} ({_format_wait(remaining)} left)"


def _anthropic_oauth_login(args) -> dict:
    from agent import anthropic_credentials as anthropic_mod
    creds = anthropic_mod.run_hermes_oauth_login_pure()
    if not creds:
        raise SystemExit("Anthropic OAuth login did not return credentials.")
    return creds


def _qwen_oauth_login(args) -> dict:
    from hermes_cli.auth_qwen import _mark_qwen_oauth_active

    creds = auth_mod.resolve_qwen_runtime_credentials(refresh_if_expiring=False)
    _mark_qwen_oauth_active(creds)
    return creds


@dataclass(frozen=True)
class _OAuthAddSpec:
    """Per-provider parameters for the generic ``hermes auth add <provider> --type oauth`` path."""

    login: Callable[[Any], dict]
    token: Callable[[dict], str]
    # Pool ``source`` string, or a callable deriving it from the login result when one provider
    # offers several flows (Codex: device code vs browser PKCE).
    source: str | Callable[[dict], str]
    fields: Callable[[dict, str], dict]
    activate_first: bool = False
    # OpenRouter's PKCE exchange mints a plain API key (no refresh pair), so its pool entry is an
    # ``api_key`` row that happens to come from a browser login.
    auth_type: str = AUTH_TYPE_OAUTH


def _codex_login(args) -> dict:
    from hermes_cli.auth_codex_browser import codex_oauth_login
    return codex_oauth_login(args)


def _codex_pool_source(creds: dict) -> str:
    if creds.get("source") == "loopback_pkce":
        return f"{SOURCE_MANUAL}:loopback_pkce"
    return SOURCE_MANUAL_DEVICE_CODE


_OAUTH_ADD_SPECS: dict[str, _OAuthAddSpec] = {
    "anthropic": _OAuthAddSpec(
        login=_anthropic_oauth_login,
        token=lambda creds: creds["access_token"],
        source=f"{SOURCE_MANUAL}:hermes_pkce",
        fields=lambda creds, provider: {
            "refresh_token": creds.get("refresh_token"),
            "expires_at_ms": creds.get("expires_at_ms"),
            # Minted by Anthropic's login, never a providers.anthropic proxy's (as openrouter_pkce).
            "base_url": PROVIDER_REGISTRY[provider].inference_base_url}),
    "openai-codex": _OAuthAddSpec(
        login=_codex_login,
        token=lambda creds: creds["tokens"]["access_token"],
        source=_codex_pool_source,
        fields=lambda creds, provider: {
            "refresh_token": creds["tokens"].get("refresh_token"),
            "base_url": creds.get("base_url"),
            "last_refresh": creds.get("last_refresh")},
        activate_first=True),
    "xai-oauth": _OAuthAddSpec(
        login=lambda args: auth_mod._xai_oauth_device_code_login(
            timeout_seconds=getattr(args, "timeout", None) or 20.0,
            open_browser=not getattr(args, "no_browser", False)),
        token=lambda creds: creds["tokens"]["access_token"],
        source=SOURCE_MANUAL_DEVICE_CODE,
        fields=lambda creds, provider: {
            "refresh_token": creds["tokens"].get("refresh_token"),
            "base_url": creds.get("base_url") or auth_mod.DEFAULT_XAI_OAUTH_BASE_URL,
            "last_refresh": creds.get("last_refresh")},
        activate_first=True),
    "qwen-oauth": _OAuthAddSpec(
        login=_qwen_oauth_login,
        token=lambda creds: creds["api_key"],
        source=f"{SOURCE_MANUAL}:qwen_cli",
        fields=lambda creds, provider: {"base_url": creds.get("base_url")}),
    "minimax-oauth": _OAuthAddSpec(
        login=lambda args: auth_mod._minimax_oauth_login(
            open_browser=not getattr(args, "no_browser", False),
            timeout_seconds=getattr(args, "timeout", None) or 15.0),
        token=lambda creds: creds["access_token"],
        source=f"{SOURCE_MANUAL}:minimax_oauth",
        fields=lambda creds, provider: {
            "refresh_token": creds.get("refresh_token"), "base_url": creds.get("inference_base_url")}),
    "openrouter": _OAuthAddSpec(
        login=lambda args: auth_mod._openrouter_pkce_login(
            open_browser=not getattr(args, "no_browser", False),
            timeout_seconds=float(getattr(args, "timeout", None) or 300.0)),
        token=lambda creds: creds["api_key"],
        source=f"{SOURCE_MANUAL}:openrouter_pkce",
        # The PKCE key is minted by openrouter.ai, never a providers.openrouter proxy's.
        fields=lambda creds, provider: {"base_url": OPENROUTER_BASE_URL},
        auth_type=AUTH_TYPE_API_KEY),
}


def _ask(prompt: str, reader: Callable[[str], str] | None = None) -> str | None:
    """Stripped answer from *reader* (default ``input``); None when the user hits EOF / Ctrl-C."""
    try:
        return (reader or input)(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return None


def _add_nous_oauth_credential(args, provider: str) -> PooledCredential:
    """``hermes auth add nous --type oauth``: shared-credential import, else device-code login."""
    custom_label = (getattr(args, "label", None) or "").strip() or None
    timeout = getattr(args, "timeout", None) or 15.0

    def _persist(creds: dict, what: str) -> PooledCredential:
        # `--label` is embedded into providers.nous so label_from_token doesn't overwrite it on every
        # subsequent load_pool("nous").
        from hermes_cli.anon_auth import settle_after_upgrade
        from hermes_cli.guest_handoff import drain, result_lines
        entry = auth_mod.persist_nous_credentials(creds, label=custom_label)
        handoff = drain()  # a replaced free tier hands its apps over once the save lands
        settle_after_upgrade(creds)  # a config left on the free tier's route moves to the account
        shown_label = entry.label if entry is not None else label_from_token(
            creds.get("access_token", ""), f"{provider}-oauth-1")
        print(f'{what} {provider} OAuth {"device-code " if what == "Saved" else ""}credentials: "{shown_label}"')
        for line in (line for view in handoff for line in result_lines(view)):
            print(f"  {line}")
        return entry

    # Codex-style auto-import: a shared Nous credential at <hermes-root>/shared/nous_auth.json
    # (written by any previous login) makes `hermes --profile <name> auth add nous --type oauth`
    # a one-tap operation for multi-profile users.
    from hermes_cli.anon_auth import is_guest_state
    from hermes_cli.auth_nous import nous_grant_expiring

    # A shared grant about to expire renews nothing when imported, and an already-signed-in profile
    # running `hermes auth add nous` is renewing consent (e.g. for `cloud_agents:manage`), so both
    # go straight to a fresh device-code approval.
    current = auth_mod.get_provider_auth_state("nous")
    already_signed_in = bool(current and current.get("access_token") and not is_guest_state(current))
    if (not already_signed_in and (shared := auth_mod._read_shared_nous_state())
            and not is_guest_state(shared) and not nous_grant_expiring(shared)):
        try:
            found = f"Found existing Nous OAuth credentials at {auth_mod._nous_shared_store_path()}"
        except RuntimeError:
            found = "Found existing shared Nous OAuth credentials"
        print()
        print(found)
        do_import = _ask("Import these credentials? [Y/n]: ")
        if do_import is None or do_import.lower() in {"", "y", "yes"}:
            print("Rehydrating Nous session from shared credentials...")
            rehydrated = auth_mod._try_import_shared_nous_state(timeout_seconds=timeout)
            if rehydrated is not None:
                return _persist(rehydrated, "Imported")
            # Expired refresh_token, portal down, etc. — fall through to device-code.
            print("Could not refresh shared credentials — falling back to device-code login.")

    try:
        creds = auth_mod._nous_device_code_login(
            portal_base_url=getattr(args, "portal_url", None),
            inference_base_url=getattr(args, "inference_url", None),
            client_id=getattr(args, "client_id", None), scope=getattr(args, "scope", None),
            open_browser=not getattr(args, "no_browser", False), timeout_seconds=timeout,
            insecure=bool(getattr(args, "insecure", False)), ca_bundle=getattr(args, "ca_bundle", None))
    except auth_mod.AuthError:
        raise  # auth_add_command words these
    except (SignInCopyError, OSError, httpx.HTTPError) as exc:
        # The device flow also ends in a code that ran out (DeviceCodeExpired, an OSError), one the
        # portal refused (SignInCopyError) or an unreachable portal: the copy `hermes model` prints.
        raise SystemExit("\n".join(sign_in_failure_lines(exc, retry_command="hermes auth add nous"))) from exc
    return _persist(creds, "Saved")


def _unsuppress_provider_sources(provider: str) -> None:
    """Clear ALL suppressions for this provider — re-adding a credential is a strong signal the
    user wants auth re-enabled. Covers env:* (shell-exported vars), provider CLI tokens, claude_code,
    qwen-cli, device_code (codex), etc. — one consistent re-engagement pattern."""
    try:
        suppressed = auth_mod._load_auth_store().get("suppressed_sources", {})
        for src in list(suppressed.get(provider, []) or []):
            auth_mod.unsuppress_credential_source(provider, src)
    except Exception:
        pass


def _add_api_key_credential(args, provider: str, pool) -> PooledCredential:
    # Through ``_ask``: a closed stdin or Ctrl-C/Ctrl-D at either prompt is "no answer", which
    # ends on a clean exit with nothing saved, not a traceback.
    token = ((getattr(args, "api_key", None) or "").strip()
             or _ask("Paste your API key: ", masked_secret_prompt) or "")
    if not token:
        raise SystemExit("No API key provided.")
    default_label = f"api-key-{len(pool.entries()) + 1}"
    label = (getattr(args, "label", None) or "").strip()
    if not label and sys.stdin.isatty():
        label = _ask(f"Label (optional, default: {default_label}): ", line_input)
        if label is None:
            raise SystemExit("Cancelled; no credential added.")
    label = label or default_label
    entry = PooledCredential(
        provider=provider, id=uuid.uuid4().hex[:6], label=label, auth_type=AUTH_TYPE_API_KEY,
        priority=0, source=SOURCE_MANUAL, access_token=token, base_url=_provider_base_url(provider))
    entry = pool.add_entry(entry)
    print(f'Added {provider} credential #{len(pool.entries())}: "{label}"')
    return entry


def auth_add_command(args) -> None:
    provider = _typed_provider(getattr(args, "provider", ""))
    if dispatch_plugin_auth("add", args, provider):
        return
    configured_provider = _configured_provider_entry(provider)
    if not _is_known_provider(provider, configured_provider):
        raise _unknown_provider_exit(provider)
    if (error := plugin_missing_auth_handler_error(provider, "add")) is not None:
        raise error
    if configured_provider is not None:
        _migrate_legacy_custom_pool_key(provider, configured_provider["pool_key"])

    is_custom = provider.startswith(CUSTOM_POOL_PREFIX)
    if is_custom:
        from agent.custom_entry_pool import custom_pool_is_shared, raw_custom_pool_owners
        if custom_pool_is_shared(provider):
            alternatives: set[str] = set()
            for owner in raw_custom_pool_owners(provider):
                slug = str(owner.get("provider_key") or "").strip()
                if slug and slug.lower() != provider and not custom_pool_is_shared(slug):
                    alternatives.add(slug)
                    continue
                name = _normalize_custom_pool_name(str(owner.get("name") or ""))
                fallback_key = f"{CUSTOM_POOL_PREFIX}{name}" if name else ""
                if fallback_key and fallback_key != provider and not custom_pool_is_shared(fallback_key):
                    alternatives.add(fallback_key)
            slugs = sorted(alternatives)
            hint = f" Use a specific provider id instead: {', '.join(slugs)}." if slugs else ""
            raise SystemExit(
                f"Provider '{provider}' matches multiple configured custom endpoints and cannot "
                f"record a single endpoint URL.{hint}"
            )
    requested_type = str(getattr(args, "auth_type", "") or "").strip().lower()
    if requested_type == "api-key":
        requested_type = AUTH_TYPE_API_KEY
    elif not requested_type:
        oauth_default = provider in _OAUTH_DEFAULT_PROVIDERS and not is_custom
        requested_type = AUTH_TYPE_OAUTH if oauth_default else AUTH_TYPE_API_KEY

    pool = load_pool(provider)
    if not is_custom:
        _unsuppress_provider_sources(provider)

    wanted_priority = getattr(args, "priority", None)
    try:
        entry = _add_credential(args, provider, pool, requested_type)
    except auth_mod.AuthError as exc:
        # A denied / mismatched / timed-out OAuth login is a user-facing outcome, not a crash.
        raise SystemExit(f"Login failed: {auth_mod.format_auth_error(exc)}") from exc
    except CredentialNotSavedError as exc:
        raise SystemExit(str(exc)) from exc
    if wanted_priority is not None:
        placed_pool = load_pool(provider)
        moved = placed_pool.move_entry(entry.id, int(wanted_priority))
        _report_priority(provider, placed_pool, moved, int(wanted_priority), "Placed", "at")


def _add_credential(args, provider: str, pool, requested_type: str) -> PooledCredential:
    if requested_type == AUTH_TYPE_API_KEY:
        return _add_api_key_credential(args, provider, pool)
    if provider == "nous":
        return _add_nous_oauth_credential(args, provider)

    spec = _OAUTH_ADD_SPECS.get(provider)
    if spec is None:
        raise SystemExit(f"`hermes auth add {provider}` is not implemented for auth type {requested_type} yet.")

    creds = spec.login(args)
    token = spec.token(creds)
    label = (getattr(args, "label", None) or "").strip() or label_from_token(
        token, f"{provider}-oauth-{len(pool.entries()) + 1}")
    # Every account gets a distinct, self-contained pool entry instead of routing through a
    # singleton save path (which collapsed every added account into the latest login).
    # ``manual:*`` entries refresh from their own token pair, so they need no singleton shadow.
    entry = PooledCredential(
        provider=provider, id=uuid.uuid4().hex[:6], label=label, auth_type=spec.auth_type, priority=0,
        source=spec.source(creds) if callable(spec.source) else spec.source,
        access_token=token, **spec.fields(creds, provider))
    existing = pool.entries()
    entry = pool.add_entry(entry)
    # The first Codex/xAI credential becomes the active provider (as the old singleton save path
    # did implicitly); subsequent adds leave the active provider as-is.
    if spec.activate_first and not existing:
        auth_mod.mark_provider_active_if_unset(provider)
    print(f'Added {provider} OAuth credential #{len(pool.entries())}: "{entry.label}"')
    if provider == "openai-codex":
        _warn_same_codex_account(token, existing)
    return entry


def _warn_same_codex_account(token: str, existing: list[PooledCredential]) -> None:
    """Tell the user when a fresh Codex login is the same OpenAI account as a pooled credential.

    Two logins of one account share a single token family upstream: the provider revokes the
    older grant, so the second credential adds no quota and silently kills the first (#47096).
    Only distinct accounts rotate independently — the pool cannot keep both alive.
    """
    identity = _codex_principal_identity(token)
    if identity is None:
        return
    for position, sibling in enumerate(existing, start=1):
        if _codex_principal_identity(sibling.access_token) == identity:
            print(f'warning: this login is the same OpenAI account as openai-codex credential #{position} '
                  f'("{sibling.label}"). Both logins share one token family, so OpenAI will revoke the older one '
                  "and you gain no extra quota. Log into a different account instead, or keep just one "
                  f"(`hermes auth remove openai-codex {position}`).", file=sys.stderr)
            return


def _report_priority(provider: str, pool, moved, requested: int, verb: str, prep: str) -> None:
    """Print the effective priority and say why it differs from the request, if it does."""
    print(f'{verb} {provider} credential "{moved.label}" {prep} priority {moved.priority} '
          f"(#{moved.priority + 1} in `hermes auth list {provider}`)")
    size = len(pool.entries())
    if moved.priority != requested:
        if requested < 0 or requested >= size:
            reason = f"the pool has {size} credentials, so it was clamped"
        else:
            reason = "anthropic keeps manually added credentials ahead of seeded ones"
        print(f"note: requested priority {requested}; effective priority is {moved.priority} "
              f"because {reason}.", file=sys.stderr)
    strategy = get_pool_strategy(provider)
    if strategy != STRATEGY_FILL_FIRST:
        print(f"note: {provider} uses the {strategy} strategy; priority only orders "
              f"fill_first selection.", file=sys.stderr)


def auth_priority_command(args) -> None:
    """`hermes auth priority <provider> <target> <priority>`: reorder one pooled credential."""
    provider = _typed_provider(getattr(args, "provider", ""), listed=True)
    pool = load_pool(provider)
    index, matched, error = pool.resolve_target(getattr(args, "target", None))
    if matched is None or index is None:
        raise SystemExit(f"{error} Provider: {provider}.")
    requested = int(args.priority)
    moved = pool.move_entry(matched.id, requested)
    if moved is None:
        raise SystemExit(f'No credential matching "{getattr(args, "target", None)}" for provider {provider}.')
    _report_priority(provider, pool, moved, requested, "Set", "to")


def _free_tier_lines() -> tuple[str, str]:
    """The two-line free-tier rendering shared by every auth display surface (R-USR-1)."""
    from hermes_cli.anon_auth import FREE_TIER_LABEL, GUEST_MODEL, UPGRADE_HINT
    return f"{FREE_TIER_LABEL} · {GUEST_MODEL}", UPGRADE_HINT


def _is_free_tier_entry(entry) -> bool:
    from hermes_cli.anon_auth import is_guest_state
    return is_guest_state(getattr(entry, "extra", None))


def auth_list_command(args) -> None:
    provider_filter = _typed_provider(getattr(args, "provider", "") or "", listed=True)
    if provider_filter:
        providers = [provider_filter]
    else:
        credential_pool = auth_mod._load_auth_store().get("credential_pool")
        providers = sorted({
            *(pid for pid, _ in canonical_registry_rows()), "openrouter", *list_custom_pool_providers(),
            *(e["provider_key"] for e in _raw_provider_entries() if e["provider_key"]),
            *(e["provider_key"] for e in _get_custom_provider_entries() if e["provider_key"]),
            *(credential_pool.keys() if isinstance(credential_pool, dict) else ())})
    for provider in providers:
        pool = load_pool(provider)
        entries = pool.entries()
        if not entries:
            continue
        current = pool.peek()
        if provider == "nous" and all(_is_free_tier_entry(e) for e in entries):
            # The free tier is not a credential the user added; never list it as one.
            label, hint = _free_tier_lines()
            print(f"{provider}: {label}")
            print(f"  {hint}")
            print()
            continue
        print(f"{provider} ({len(entries)} credentials):")
        for idx, entry in enumerate(entries, start=1):
            marker = "← " if current is not None and entry.id == current.id else "  "
            status = _format_exhausted_status(entry)
            source = _display_source(entry.source)
            row = (
                f"  #{idx}  {entry.label:<20} {entry.auth_type:<7} "
                f"id={entry.id} priority={entry.priority} {source}{status} {marker}"
            )
            print(row.rstrip())
            for model, left in _active_model_cooldowns(entry):
                print(f"        cooling down for {model} ({_format_wait(left)} left)")
        if any(_active_model_cooldowns(entry) for entry in entries):
            print(f"  Model cooldowns expire on their own; `hermes auth reset {provider}` clears them now.")
        print()
    if not provider_filter or provider_filter in EXTERNAL_LOGIN_PROVIDERS:
        _print_external_login_notice()


def _print_external_login_notice() -> None:
    """One line telling the user why no Codex CLI / Claude Code login shows up when adoption is off."""
    from agent.credential_sources import (
        EXTERNAL_LOGINS_NOT_ADOPTED_NOTICE, adopt_external_logins_enabled, cli_login_served_by)
    if not adopt_external_logins_enabled():
        print(EXTERNAL_LOGINS_NOT_ADOPTED_NOTICE)
    elif served_by := cli_login_served_by("claude_code"):
        print(f"anthropic: the Claude Code login is used by {served_by}, not borrowed for this provider. "
              "Run `hermes auth add anthropic` to give it a login of its own.")


    _print_oauth_heal_notices()


def _print_oauth_heal_notices() -> None:
    """Tell the user when load_pool() just consolidated a forked OAuth grant."""
    for note in auth_mod.consume_oauth_heal_notices():
        print(f"note: {note}")


def auth_remove_command(args) -> None:
    provider = _typed_provider(getattr(args, "provider", ""), listed=True)
    target = getattr(args, "target", None)
    target = getattr(args, "index", None) if target is None else target
    pool = load_pool(provider)
    index, matched, error = pool.resolve_target(target)
    if matched is None or index is None:
        raise SystemExit(f"{error} Provider: {provider}.")
    removed = pool.remove_index(index)
    if removed is None:
        raise SystemExit(f'No credential matching "{target}" for provider {provider}.')
    print(f"Removed {provider} credential #{index} ({removed.label})")
    for line in release_removed_source(provider, removed):
        print(line)


def release_removed_source(provider: str, removed) -> list[str]:
    """Clean up and suppress the source a removed pool row came from, so the next load does not seed it
    back; the lines to tell the user."""
    from agent.credential_sources import find_removal_step
    canonical = _normalize_provider(provider)
    if canonical != provider:
        # An alias-named pool is residue: its source (an env var, a login file) also backs the
        # canonical pool, so clearing it would sign the working credential out. Only the row goes,
        # and the source is suppressed under the alias key alone so the alias pool's reload does
        # not seed it back.
        if find_removal_step(canonical, removed.source) is None:
            return []
        auth_mod.suppress_credential_source(provider, removed.source)
        return [f"Left {removed.source} in place: {canonical} still reads it."]

    # Every credential source Hermes reads from (env vars, external OAuth files, auth.json blocks,
    # custom config) has a RemovalStep in agent.credential_sources; it does the source-specific
    # cleanup while suppression + user-facing output are centralised here.
    step = find_removal_step(provider, removed.source)
    if step is None:  # unregistered source, e.g. "manual": nothing external to clean up
        return []
    result = step.remove_fn(provider, removed)
    if result.suppress:
        auth_mod.suppress_credential_source(provider, removed.source)
    return [*result.cleaned, *result.hints]


def auth_reset_command(args) -> None:
    provider = _typed_provider(getattr(args, "provider", ""), listed=True)
    target = getattr(args, "target", None)
    pool = load_pool(provider)
    if target is None or not str(target).strip():
        count = pool.reset_statuses()
        print(f"Reset status on {count} {provider} credentials")
        return
    index, matched, error = pool.resolve_target(target)
    if matched is None or index is None:
        raise SystemExit(f"{error} Provider: {provider}.")
    cleared = pool.reset_status(matched.id)
    if cleared is None:
        raise SystemExit(f'No credential matching "{target}" for provider {provider}.')
    print(f"Reset status on {provider} credential #{index} ({cleared.label})")


def auth_refresh_command(args) -> None:
    """`hermes auth refresh <provider> [target]`: force one pooled OAuth entry to refresh.

    A successful refresh rotates the stored tokens and clears the entry's local
    exhaustion block, returning it to rotation before its persisted
    ``last_error_reset_at`` elapses. It proves the grant is alive, not that the
    provider's quota is back: if the account is still capped, the next request
    429s and benches it again. Failure leaves the pool's own verdict in place.
    """
    # Plugin refresh handlers register under the canonical id; the pool is the one `auth list` shows.
    if dispatch_plugin_auth("refresh", args, _normalize_provider(getattr(args, "provider", ""))):
        return
    provider = _typed_provider(getattr(args, "provider", ""), listed=True)
    target = getattr(args, "target", None)
    pool = load_pool(provider)
    entries = pool.entries()
    if not entries:
        raise SystemExit(f"No {provider} credentials in the pool.")
    if target is None or not str(target).strip():
        if len(entries) != 1:
            raise SystemExit(
                f"{provider} has {len(entries)} credentials; pass an index, entry id, or exact "
                f"label (see `hermes auth list {provider}`).")
        index, matched = 1, entries[0]
    else:
        index, matched, error = pool.resolve_target(target)
        if matched is None or index is None:
            raise SystemExit(f"{error} Provider: {provider}.")
    canonical = _normalize_provider(provider)
    # An alias-keyed pool (`codex` beside `openai-codex`) lists the row, but refresh dispatches on the
    # pool's own id: name the provider that can renew it instead of "not a refreshable OAuth credential".
    if canonical != provider and is_refreshable_oauth_provider(canonical) and matched.auth_type == AUTH_TYPE_OAUTH:
        raise SystemExit(
            f"{provider} credential #{index} ({matched.label}) is stored under the alias pool {provider!r}, "
            f"which only the {canonical} pool can refresh. Sign in again with "
            f"`hermes auth add {canonical} --type oauth`.")
    if (not is_refreshable_oauth_provider(provider) or matched.auth_type != AUTH_TYPE_OAUTH
            or not matched.refresh_token):
        raise SystemExit(
            f"{provider} credential #{index} ({matched.label}) is not a refreshable OAuth "
            f"credential.")
    # Nous's resolver is singleton-bound, not an independent-account refresher.
    if provider == "nous" and matched.source != "device_code":
        raise SystemExit(
            f"nous credential #{index} ({matched.label}) is not a refreshable OAuth "
            "credential: only the device_code singleton supports refresh. "
            "Reauthenticate with `hermes auth add nous --type oauth`.")
    refreshed = pool.try_refresh_matching(credential_id=matched.id)
    if refreshed is None:
        after = next((e for e in pool.entries() if e.id == matched.id), None)
        label = PROVIDER_REGISTRY[provider].name if provider in PROVIDER_REGISTRY else provider
        state = ("it was removed from the pool" if after is None
                 else "the saved session is no longer valid")
        raise SystemExit(
            f"Could not renew the {label} sign-in for credential #{index} ({matched.label}); {state}. "
            f"Sign in again with `hermes auth add {provider} --type oauth`.")
    status = refreshed.last_status or "ok"
    if status == "ok":
        print(f"Refreshed {provider} credential #{index} ({refreshed.label}); status: ok")
    else:
        # A peer already rotated this grant and the pool adopted it without clearing status.
        print(f"Adopted current tokens for {provider} credential #{index} ({refreshed.label}); "
              f"status still: {status}")


def _moved_auth_hint(action: str, provider: str) -> str:
    """``hermes auth status|logout spotify`` after Spotify left core for its plugin's own command."""
    from hermes_cli.left_core_migration import moved_command_hint
    return moved_command_hint("hermes auth", provider, action)


def auth_status_command(args) -> None:
    provider = _typed_provider(getattr(args, "provider", "") or "")
    if not provider:
        raise SystemExit("Provider is required. Example: `hermes auth status nous`.")
    if dispatch_plugin_auth("status", args, provider):
        return
    if moved := _moved_auth_hint("status", provider):
        raise SystemExit(moved)
    if auth_mod.uses_single_use_refresh_grants(provider):
        load_pool(provider)  # runs the forked-grant heal first so the report reflects the consolidated grant
    status = auth_mod.get_auth_status(provider)
    _print_oauth_heal_notices()
    if status.get("free_tier"):
        # Free tier: not an account login, so no account fields; point at the upgrade path.
        label, hint = _free_tier_lines()
        print(f"{provider}: {label}")
        print(f"  {hint}")
        return
    if not status.get("logged_in"):
        reason = status.get("error")
        print(f"{provider}: logged out" + (f" ({reason})" if reason else ""))
        if provider in EXTERNAL_LOGIN_PROVIDERS:
            _print_external_login_notice()
        return
    print(f"{provider}: logged in")
    for key in ("auth_type", "client_id", "redirect_uri", "scope", "expires_at", "api_base_url"):
        value = status.get(key)
        if value:
            print(f"  {key}: {value}")
    if provider == "nous":
        from hermes_cli.guest_handoff import drain, handoff_status, status_lines
        drain()   # a move left retrying gets its next try now
        for line in status_lines(handoff_status()):
            print(f"  {line}")
    # A device-code grant dies on its own schedule whatever the token says, so an operator has to
    # be told the date while a re-login is still possible. Without this the first sign of expiry
    # is the refused refresh that takes the instance down (#135518).
    if status.get("grant_expiring"):
        approved = status.get("grant_obtained_at")
        origin = f"device-code grant, approved {approved}" if approved else "reported by Nous Portal"
        print(f"  grant expires: {status.get('grant_expires_at')} ({origin}) — "
              f"re-login soon with `hermes auth add {provider} --type oauth`")


def auth_logout_command(args) -> None:
    # Normalized like `auth add`/`status`: the store is keyed by canonical id, so a raw
    # `OpenAI-Codex` cleared nothing yet still reset the config and reported a logout.
    provider = _typed_provider(getattr(args, "provider", None) or "") or None
    if dispatch_plugin_auth("logout", args, provider or ""):
        return
    if moved := _moved_auth_hint("logout", provider or ""):
        raise SystemExit(moved)
    if target_sub := str(getattr(args, "sub", None) or "").strip():
        # The built-in logout clears the provider's whole credential set; refuse before touching it.
        raise SystemExit(
            f"Provider '{provider}' does not support targeted logout with --sub {target_sub!r}; "
            f"nothing was changed. Use `hermes auth remove {provider} <target>` to remove one "
            f"credential, or run `hermes auth logout {provider}` without --sub to log out entirely."
        )
    auth_mod.logout_command(SimpleNamespace(provider=provider))


def _profile_disconnect_account(provider: str, sub: str | None) -> bool:
    """Run the provider profile's ``disconnect_account(mode="disconnect", sub=...)`` — the same hook
    Desktop/webapp call — so a plugin implements disconnect once. False = the profile declares none."""
    from providers import get_provider_profile

    profile = get_provider_profile(provider) if provider else None
    disconnect_fn = getattr(profile, "disconnect_account", None)
    if not callable(disconnect_fn):
        return False
    target_sub = str(sub or "").strip() or None
    try:
        outcome: dict[str, Any] = dict(disconnect_fn(mode="disconnect", sub=target_sub) or {})
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f"{provider} disconnect failed: {type(exc).__name__}: {exc}") from exc
    from hermes_cli.auth_plugin_providers import disconnect_refusal

    if refused := disconnect_refusal(outcome, provider):
        raise SystemExit(f"{refused[1]} Nothing was disconnected.")
    revoked = outcome.get("revoked")
    suffix = "" if revoked is None else (" (remote access revoked)" if revoked else " (remote revocation not confirmed)")
    print(f"Disconnected {provider}{suffix}.")
    return True


def auth_disconnect_command(args) -> None:
    """``hermes auth disconnect <provider> [--sub SUB]``: revoke remote grant + wipe local credentials."""
    raw_provider = getattr(args, "provider", None)
    provider = _typed_provider(raw_provider or "")
    if dispatch_plugin_auth("disconnect", args, provider):
        return
    if _profile_disconnect_account(provider, getattr(args, "sub", None)):
        return
    if moved := _moved_auth_hint("disconnect", provider):
        raise SystemExit(moved)
    raise SystemExit(
        f"Provider '{provider or raw_provider}' does not support remote account disconnection via "
        f"`hermes auth disconnect`. Use `hermes auth logout {provider or raw_provider}` instead."
    )


def _print_bedrock_status() -> None:
    """Show AWS Bedrock credential status (not in the pool — uses boto3 chain)."""
    try:
        from agent.bedrock_adapter import has_aws_credentials, resolve_aws_auth_env_var, resolve_bedrock_region
        if not has_aws_credentials():
            return
        region = resolve_bedrock_region()
        print("bedrock (AWS SDK credential chain):")
        print(f"  Auth: {resolve_aws_auth_env_var() or 'unknown'}")
        print(f"  Region: {region}")
        try:
            import boto3
            arn = boto3.client("sts", region_name=region).get_caller_identity().get("Arn", "unknown")
            print(f"  Identity: {arn}")
        except Exception:
            print("  Identity: (could not resolve — boto3 STS call failed)")
        print()
    except ImportError:
        pass  # boto3 or bedrock_adapter not available


def _print_azure_entra_status() -> None:
    """Show Azure Foundry Entra ID status when model.provider is azure-foundry with entra_id auth."""
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        model_cfg = cfg.get("model") if isinstance(cfg, dict) else None
        if not isinstance(model_cfg, dict) or (
            str(model_cfg.get("provider") or "").strip().lower() != "azure-foundry"
            or str(model_cfg.get("auth_mode") or "").strip().lower() != "entra_id"):
            return
        from agent.azure_identity_adapter import (
            EntraIdentityConfig, SCOPE_AI_AZURE_DEFAULT, describe_active_credential, has_azure_identity_installed,
        )
        base_url = str(model_cfg.get("base_url") or "").strip()
        entra = model_cfg.get("entra") or {}
        scope = (str(entra.get("scope") or "").strip() if isinstance(entra, dict) else "") or SCOPE_AI_AZURE_DEFAULT
        print("azure-foundry (Microsoft Entra ID):")
        print(f"  Endpoint: {base_url or '(not configured)'}")
        print(f"  Scope: {scope}")
        if not has_azure_identity_installed():
            print("  Status: ⚠ azure-identity not installed")
            print("  From the Hermes environment, run: "
                  f"{install_hint('azure-identity')}")
            print("  Then restart Hermes.")
        else:
            info = describe_active_credential(config=EntraIdentityConfig(scope=scope), timeout_seconds=10.0)
            env_sources = info.get("env_sources") or []
            if info.get("ok"):
                print(f"  Status: ✓ token acquired ({', '.join(env_sources) if env_sources else 'default chain'})")
            else:
                print(f"  Status: ⚠ {info.get('error') or 'credential chain exhausted'}")
                if info.get("hint"):
                    print(f"  Hint: {info['hint']}")
        print()
    except Exception:
        pass


def _interactive_auth() -> None:
    """Interactive credential pool management when `hermes auth` is called bare."""
    print("Credential Pool Status")
    print("=" * 50)
    auth_list_command(SimpleNamespace(provider=None))
    _print_bedrock_status()
    _print_azure_entra_status()
    print()

    choices = [
        "Add a credential", "Remove a credential", "Reset cooldowns for a provider",
        "Set rotation strategy for a provider", "Exit"]
    print("What would you like to do?")
    for i, choice in enumerate(choices, 1):
        print(f"  {i}. {choice}")
    raw = _ask("\nChoice: ")
    handler = {"1": _interactive_add, "2": _interactive_remove, "3": _interactive_reset,
               "4": _interactive_strategy}.get(raw)
    if handler is not None:
        handler()


def _pick_provider(prompt: str = "Provider", *, prefer_stored_pool: bool = False) -> str:
    """Prompt for a provider name with auto-complete hints."""
    from providers import unlisted_provider_names
    known = sorted(({pid for pid, _ in canonical_registry_rows()} - unlisted_provider_names()) | {"openrouter"})
    custom_display = [entry["name"] for entry in _get_custom_provider_entries()]
    print(f"\nKnown providers: {', '.join(known)}")
    if custom_display:
        print(f"Custom endpoints: {', '.join(custom_display)}")
    raw = _ask(f"{prompt}: ", line_input)
    if raw is None:
        raise SystemExit()
    return _resolve_listed_pool(raw) if prefer_stored_pool else _normalize_provider(raw)


def _interactive_add() -> None:
    provider = _pick_provider("Provider to add credential for")
    if dispatch_plugin_auth("add", SimpleNamespace(provider=provider), provider):
        return
    configured_provider = _configured_provider_entry(provider)
    if not _is_known_provider(provider, configured_provider):
        raise _unknown_provider_exit(provider)
    if (error := plugin_missing_auth_handler_error(provider, "add")) is not None:
        raise error

    auth_type = "api_key"
    if provider in _OAUTH_CAPABLE_PROVIDERS:
        print(f"\n{provider} supports both API keys and OAuth login.")
        print("  1. API key (paste a key from the provider dashboard)")
        print("  2. OAuth login (authenticate via browser)")
        type_choice = _ask("Type [1/2]: ")
        if type_choice is None:
            return
        if type_choice == "2":
            auth_type = "oauth"
    label = _ask("Label / account name (optional): ", line_input)
    if label is None:
        return
    auth_add_command(SimpleNamespace(
        provider=provider, auth_type=auth_type, label=label or None, api_key=None,
        portal_url=None, inference_url=None, client_id=None, scope=None,
        no_browser=False, timeout=None, insecure=False, ca_bundle=None))


def _interactive_remove() -> None:
    provider = _pick_provider("Provider to remove credential from", prefer_stored_pool=True)
    pool = load_pool(provider)
    if not pool.has_credentials():
        print(f"No credentials for {provider}.")
        return
    for i, e in enumerate(pool.entries(), 1):
        print(f"  #{i}  {e.label:25s} {e.auth_type:10s} {e.source}{_format_exhausted_status(e)} [id:{e.id}]")
    raw = _ask("Remove #, id, or label (blank to cancel): ", line_input)
    if raw:
        auth_remove_command(SimpleNamespace(provider=provider, target=raw))


def _interactive_reset() -> None:
    auth_reset_command(SimpleNamespace(provider=_pick_provider("Provider to reset cooldowns for", prefer_stored_pool=True)))


_STRATEGY_DESCRIPTIONS = {
    STRATEGY_FILL_FIRST: "Use first key until exhausted, then next",
    STRATEGY_ROUND_ROBIN: "Cycle through keys evenly",
    STRATEGY_LEAST_USED: "Always pick the least-used key",
    STRATEGY_RANDOM: "Random selection"}


def _interactive_strategy() -> None:
    provider = _pick_provider("Provider to set strategy for")
    current = get_pool_strategy(provider)
    strategies = list(_STRATEGY_DESCRIPTIONS)

    print(f"\nCurrent strategy for {provider}: {current}")
    print()
    for i, s in enumerate(strategies, 1):
        print(f"  {i}. {s:15s} — {_STRATEGY_DESCRIPTIONS[s]}{' ←' if s == current else ''}")
    raw = _ask("\nStrategy [1-4]: ")
    if not raw:
        return
    try:
        strategy = strategies[int(raw) - 1]
    except (ValueError, IndexError):
        print("Invalid choice.")
        return
    from hermes_cli.config import load_config, save_config
    cfg = load_config()
    pool_strategies = cfg.get("credential_pool_strategies")
    if not isinstance(pool_strategies, dict):
        pool_strategies = {}
    pool_strategies[provider] = strategy
    cfg["credential_pool_strategies"] = pool_strategies
    save_config(cfg)
    print(f"Set {provider} strategy to: {strategy}")


def auth_upgrade_command(args) -> None:
    """``hermes auth upgrade``: sign the free tier into a Nous account, keeping its connectors."""
    from hermes_cli.anon_auth import upgrade_guest
    code = upgrade_guest(args)
    if code:
        raise SystemExit(code)


_AUTH_ACTIONS = {
    "add": auth_add_command, "list": auth_list_command, "remove": auth_remove_command,
    "reset": auth_reset_command, "priority": auth_priority_command, "refresh": auth_refresh_command, "status": auth_status_command,
    "logout": auth_logout_command, "disconnect": auth_disconnect_command, "upgrade": auth_upgrade_command}


def auth_command(args) -> None:
    handler = _AUTH_ACTIONS.get(getattr(args, "auth_action", ""))
    if handler is not None:
        handler(args)
    else:
        _interactive_auth()  # no subcommand
