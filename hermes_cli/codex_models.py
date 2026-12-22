"""Codex model discovery from API, local cache, and config."""

from __future__ import annotations

import json
import logging
import os
import re
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import List, Optional

from hermes_cli.route_identity import normalize_route_base_url

logger = logging.getLogger(__name__)


# Curated offline fallback (first-run, transient API failure). Only slugs the ChatGPT Codex
# OAuth backend actually accepts: the public API's "-pro" variants and the retired slugs in
# hermes_cli/model_retirement.py (gpt-5.5, gpt-5.4, gpt-5.4-mini, gpt-5.3-codex-spark) plus the
# older gpt-5.3-codex / gpt-5.2-codex / gpt-5.1-codex-* return HTTP 400 there ("not supported when
# using Codex with a ChatGPT account"), so listing them leaked dead picker choices (#52492). If
# OpenAI re-enables any, live discovery (_fetch_models_from_api) picks them up automatically.
DEFAULT_CODEX_MODELS: list[str] = [
    "gpt-6-sol",  # Implicit default must also work on plans without GPT-6.2.
    "gpt-6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna"]

# Synthesize a newer slug when live discovery lists an older compatible one. No row may name a
# retired slug, as target or template: synthesis also runs on live catalogs, so a retired template
# would keep inventing rows and a retired target would resurrect a dead picker entry.
_FORWARD_COMPAT_TEMPLATE_MODELS: list[tuple[str, tuple[str, ...]]] = [
    ("gpt-6-sol", ("gpt-5.6-sol",)),
    ("gpt-6-luna", ("gpt-5.6-luna",))]


def _dedupe(model_ids) -> list[str]:
    """Order-preserving dedupe."""
    return list(dict.fromkeys(model_ids))


def _add_forward_compat_models(model_ids: list[str]) -> list[str]:
    """Surface newer Codex slugs missing from live discovery when an older compatible template is
    present (Clawdbot-style synthetic forward-compat catalog)."""
    ordered = _dedupe(model_ids)
    seen = set(ordered)
    for synthetic_model, template_models in _FORWARD_COMPAT_TEMPLATE_MODELS:
        if synthetic_model not in seen and any(template in seen for template in template_models):
            ordered.append(synthetic_model)
            seen.add(synthetic_model)
    return ordered


def _add_context_variants(model_ids: list[str], windows: Optional[dict] = None) -> list[str]:
    """Insert ``<slug>-900k`` large-context picker variants after eligible base slugs.

    ``windows`` is the live account catalog's ``{slug: (context_window, max_context_window)}``; each
    slug is judged by :func:`agent.model_metadata.codex_extended_window`, so a new catalog model with
    a larger max gets its variant with no code change, and a slug the catalog does not extend gets
    none. Slugs without catalog windows (offline hints, forward-compat rows) use the offline allowlist.
    Base slugs keep the cheaper advertised window; the suffix is stripped before the wire.
    """
    from agent.model_metadata import CODEX_CONTEXT_VARIANT_SUFFIX, codex_extended_window

    out: list[str] = []
    present = set(model_ids)
    for model_id in model_ids:
        out.append(model_id)
        variant = model_id + CODEX_CONTEXT_VARIANT_SUFFIX
        if model_id.endswith(CODEX_CONTEXT_VARIANT_SUFFIX) or variant in present or variant in out:
            continue
        if codex_extended_window(model_id, *(windows or {}).get(model_id, (None, None))) is not None:
            out.append(variant)
    return out


def _finalize_codex_models(model_ids: list[str], windows: Optional[dict] = None) -> list[str]:
    """Forward-compat synthesis + large-context variant synthesis."""
    return _add_context_variants(_add_forward_compat_models(model_ids), windows)


def _catalog_windows(entries: object) -> dict[str, tuple[object, object]]:
    """``{slug: (context_window, max_context_window)}`` for the visible rows :func:`_ranked_slugs` lists."""
    visible = set(_ranked_slugs(entries))
    return {
        item["slug"].strip(): (item.get("context_window"), item.get("max_context_window"))
        for item in entries if isinstance(item, dict) and isinstance(item.get("slug"), str) and item["slug"].strip() in visible
    } if isinstance(entries, list) else {}


def codex_model_requires_account_discovery(model: str) -> bool:
    """Whether a Codex model is only advertised after account discovery."""
    from agent.reasoning_effort import is_astra_model, is_gpt62_model, is_gpt63_astra_model
    from hermes_cli.model_normalize import normalize_model_for_provider

    normalized = normalize_model_for_provider(model, "openai-codex")
    return is_astra_model(model) or is_gpt62_model(normalized) or is_gpt63_astra_model(normalized)


def codex_catalog_credential_identity() -> str:
    """Identity of the credential live discovery would use right now, for the catalog cache key.

    Access/refresh tokens rotate in place while the account-scoped catalog stays authoritative for
    the same ChatGPT principal and route, so the key includes the principal and resolved base URL,
    not the rotating token. An expired token is its own state (per route): ``_codex_catalog`` serves
    the static fallback for it, and that fallback must not outlive the refresh under the healthy
    principal's key. Opaque non-JWT tokens
    fall back to the token itself (the caller hashes every part before anything is persisted).
    """
    from hermes_cli.auth import _codex_access_token_is_expiring
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials

    try:
        # Same credential _codex_catalog lists with, so a quota cooldown keeps the principal's key.
        token, base_url = resolve_codex_catalog_credentials()
        route = normalize_route_base_url(base_url.strip())
    except Exception:  # pytest seat belt: no live catalog either way
        token = ""
    if not token:
        return "missing"
    if _codex_access_token_is_expiring(token, 0):
        return "expired\n" + route
    from agent.credential_pool import _codex_principal_identity

    principal = _codex_principal_identity(token)
    return ("/".join(principal) if principal else token) + "\n" + route


def _ranked_slugs(entries: object) -> list[str]:
    """Visible slugs from a Codex catalog ``models`` list, sorted by (priority, slug), deduped.

    Does not filter on ``supported_in_api``: that flag describes the public OpenAI API, while the
    OAuth-backed Codex backend still accepts slugs marked false there (Codex-only research previews).
    """
    sortable = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        slug = item.get("slug")
        if not isinstance(slug, str) or not slug.strip():
            continue
        visibility = item.get("visibility")
        if isinstance(visibility, str) and visibility.strip().lower() in {"hide", "hidden"}:
            continue
        priority = item.get("priority")
        rank = int(priority) if isinstance(priority, (int, float)) else 10_000
        sortable.append((rank, slug.strip()))

    sortable.sort()
    return _dedupe(slug for _, slug in sortable)


def _fetch_models_from_api(access_token: str, base_url: Optional[str] = None) -> list[str]:
    """Fetch available models from the Codex API. Returns visible models sorted by priority.

    ``base_url`` is the host the credential is routed to (resolved together with it); the
    catalog is fetched there, never from a host the credential does not belong to (#121486).
    """
    try:
        from agent.model_metadata import _codex_catalog_probe_allowed
        from hermes_cli.auth_codex import _codex_base_url
        catalog_base = (base_url or "").strip().rstrip("/") or _codex_base_url()
        if not _codex_catalog_probe_allowed(access_token, catalog_base):
            return []
        import httpx
        # The per-account catalog needs ChatGPT-Account-ID (else ``{"models":[]}`` with HTTP 200
        # masquerades as "no models") and, for residency-enforced workspaces, the residency header.
        from agent.codex_headers import codex_account_headers
        headers = {"Authorization": f"Bearer {access_token}", **codex_account_headers(access_token)}
        from agent.model_metadata import fetch_codex_catalog_entries
        entries, _status = fetch_codex_catalog_entries(
            lambda url: httpx.get(url, headers=headers, timeout=10), base_url=catalog_base)
    except Exception as exc:
        logger.debug("Failed to fetch Codex models from API: %s", exc)
        return []

    return _finalize_codex_models(_ranked_slugs(entries), _catalog_windows(entries))


def _read_codex_config(codex_home: Path) -> dict | None:
    """An absent config selects Codex defaults. An unreadable one proves no route."""
    try:
        return tomllib.loads((codex_home / "config.toml").read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        return None


def _read_default_model(codex_home: Path) -> Optional[str]:
    model = (_read_codex_config(codex_home) or {}).get("model")
    return model.strip() if isinstance(model, str) and model.strip() else None


def _read_catalog_cache(codex_home: Path) -> dict:
    try:
        raw = json.loads((codex_home / "models_cache.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _read_cache_models(codex_home: Path) -> list[str]:
    entries = _read_catalog_cache(codex_home).get("models")
    return _ranked_slugs(entries if isinstance(entries, list) else [])


def uses_codex_subscription_route(config: object, *, require_file_login: bool = False) -> bool:
    """Check both config.toml (picker) and config/read (effective thread config, including project layers)."""
    if not isinstance(config, dict):
        return False
    if config.get("profile") is not None:
        profiles, name = config.get("profiles"), config["profile"]
        if not isinstance(profiles, dict) or not isinstance(name, str) or not isinstance(profiles.get(name), dict):
            return False
        config = {**config, **profiles[name]}
    providers = config.get("model_providers", {})
    return (config.get("model_provider") in (None, "openai")
            and isinstance(providers, dict) and "openai" not in providers
            and config.get("forced_login_method") in (None, "chatgpt")
            and (not require_file_login or config.get("cli_auth_credentials_store", "file") == "file")
            and config.get("chatgpt_base_url") in (None, "https://chatgpt.com/backend-api/", "https://chatgpt.com/backend-api")
            and config.get("openai_base_url") is None and config.get("model_catalog_json") is None)


def _current_codex_login(home: Path, fetched: datetime) -> bool:
    """Local hints only. Never refresh, log or cache the credential."""
    from hermes_cli.auth_constants import _decode_jwt_claims

    path = home / "auth.json"
    auth = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(auth, dict) or auth.get("auth_mode") != "chatgpt" or auth.get("OPENAI_API_KEY"):
        return False
    tokens = auth.get("tokens")
    if not isinstance(tokens, dict) or path.stat().st_mtime > fetched.timestamp():
        return False
    claims = _decode_jwt_claims(tokens.get("access_token"))
    account, expires = tokens.get("account_id"), claims.get("exp")
    workspace = claims.get("https://api.openai.com/auth")
    return (isinstance(account, str) and bool(account.strip()) and isinstance(workspace, dict)
            and workspace.get("chatgpt_account_id") == account
            and isinstance(expires, int) and expires > datetime.now(UTC).timestamp())


def app_server_daybreak_models() -> set[str]:
    """Picker hints only: don't launch an app-server or use Hermes' OAuth account on a menu read.

    Codex owns this snapshot. Discard unscoped, stale and pre-login snapshots; the active thread
    must independently confirm the login and program through account/read and model/list.
    """
    from agent.codex_service_tiers import DAYBREAK_PROGRAM, _advertised_cyber_programs
    from terminal_backends.local import served_model_cli_env

    try:
        env = served_model_cli_env()
        home = Path(env.get("CODEX_HOME") or Path(env.get("HOME") or Path.home()) / ".codex").expanduser()
        if env.get("CODEX_API_KEY") or env.get("OPENAI_BASE_URL"):
            return set()
        if not uses_codex_subscription_route(_read_codex_config(home), require_file_login=True):
            return set()
        cache = _read_catalog_cache(home)
        entries, identity = cache.get("models"), cache.get("identity")
        # Codex's models_identity.rs writes an opaque provider/auth digest, not an account ID.
        if not isinstance(entries, list) or not isinstance(identity, str) or not re.fullmatch("[0-9a-f]{64}", identity):
            return set()
        fetched = datetime.fromisoformat(cache["fetched_at"])
        if not 0 <= (datetime.now(UTC) - fetched).total_seconds() < 3600:
            return set()
        if not _current_codex_login(home, fetched):
            return set()
    except (KeyError, OSError, TypeError, ValueError, OverflowError, RuntimeError):
        return set()
    return {entry["slug"] for entry in entries
            if isinstance(entry, dict) and isinstance(entry.get("slug"), str)
            and entry.get("visibility", "list") == "list"
            and DAYBREAK_PROGRAM in (_advertised_cyber_programs(entry) or ())
            and entry["available_access_programs"].get("daybreak_availability", "default") in ("available", "default")}


def get_codex_model_ids(access_token: Optional[str] = None, base_url: Optional[str] = None) -> list[str]:
    """Available Codex model IDs: live API (if token) > config.toml default > local cache > defaults.

    Pass the ``base_url`` resolved together with ``access_token`` (runtime/pool route) so live
    discovery asks the credential's own host. Without a live answer the result is
    ``CuratedFallbackModels``: a cache placeholder that never replaces a verified catalog, since
    account-gated rows such as Astra are absent from the offline hints."""
    codex_home = Path(os.getenv("CODEX_HOME", "").strip() or str(Path.home() / ".codex")).expanduser()
    if access_token:
        api_models = _fetch_models_from_api(access_token, base_url=base_url)
        if api_models:  # variants were judged against the catalog's windows; never re-add them here
            return _add_forward_compat_models(api_models)
    # Late: models_catalog_static builds its codex table from this module at import time.
    from hermes_cli.models_catalog_static import CuratedFallbackModels

    from hermes_cli.model_retirement import model_retirement

    # A ~/.codex config.toml or models_cache.json written before a retirement still names the
    # dead slug; only these offline hints are filtered, a live catalog stays authoritative.
    default_model = _read_default_model(codex_home)
    hints = [*([default_model] if default_model else []), *_read_cache_models(codex_home), *DEFAULT_CODEX_MODELS]
    return CuratedFallbackModels(_finalize_codex_models([
        m for m in hints
        if not codex_model_requires_account_discovery(m) and model_retirement("openai-codex", m) is None]))
