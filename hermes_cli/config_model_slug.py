"""Write-time model-slug catalog validation for ``hermes config set`` (#97656).

Warn (and, on an interactive TTY, confirm) when a model-routing leaf key
(``model`` / ``model.default``, ``delegation.model``, ``auxiliary.<task>.model``)
is set to a value absent from the resolved provider's cached catalog.

Design:
- Fail-open on lookup errors, cold/empty catalogs, custom/direct endpoints,
  sentinels (``auto``, ``custom``, ``moa``, ``none``, ``local``), and
  user-defined custom providers.
- Direct-endpoint and automatic-route safeguards match runtime resolution:
  * ``delegation.base_url`` overrides parent inheritance
    (``agent/subagents/config.py``);
  * ``auxiliary.<task>.base_url`` overrides ``provider``
    (``hermes_cli/config_route_guard.py``), and ``auto`` is a runtime
    multi-level fallback chain that cannot be validated statically;
  * an unowned/custom ``model.base_url`` skips static catalog checks.
- Blocking work (catalog probe and confirmation prompt) runs OUTSIDE
  ``edit_for_config_set`` so the config write lock is never held.
- Confirmation ``EOFError`` / ``KeyboardInterrupt`` / ``OSError`` is treated
  as a decline (abort without writing), distinct from lookup failures.
"""

from __future__ import annotations

import logging
import sys
from difflib import get_close_matches
from typing import Any, Optional

from hermes_cli.colors import Colors, color
from hermes_cli.config_set_scalars import _looks_structured_value

logger = logging.getLogger(__name__)

_SKIP_PROVIDERS = frozenset({"auto", "custom", "moa", "none", "local"})


def _model_routing_provider_key(key: str) -> Optional[str]:
    """Return the sibling ``<...>.provider`` config path for a model-routing
    leaf key, or ``None`` when *key* is not a model-routing leaf key."""
    segs = key.strip().lower().split(".")
    if segs in (["model"], ["model", "default"]):
        return "model.provider"
    if segs == ["delegation", "model"]:
        return "delegation.provider"
    if len(segs) == 3 and segs[0] == "auxiliary" and segs[2] == "model":
        return f"auxiliary.{segs[1]}.provider"
    return None


def _model_key_for_provider_path(provider_key: str) -> Optional[str]:
    """Inverse of :func:`_model_routing_provider_key`: return the sibling
    ``<...>.model`` path when setting a model-routing provider key."""
    segs = provider_key.strip().lower().split(".")
    if segs == ["model", "provider"]:
        return "model.default"
    if segs == ["delegation", "provider"]:
        return "delegation.model"
    if len(segs) == 3 and segs[0] == "auxiliary" and segs[2] == "provider":
        return f"auxiliary.{segs[1]}.model"
    return None


def _config_node(container: Any, path: str) -> Any:
    """Walk *container* by dotted *path*, returning the node or ``None``."""
    node = container
    for seg in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(seg)
    return node


def _normalize_provider(raw: str) -> str:
    try:
        from hermes_cli.models import normalize_provider
        return str(normalize_provider(raw) or "").strip().lower()
    except (ImportError, AttributeError, TypeError, ValueError):
        return raw.strip().lower()


def _provider_skips_catalog_validation(provider: str) -> bool:
    """True when *provider* must not be checked against a static catalog."""
    raw = (provider or "").strip()
    if not raw:
        return True
    lower = raw.lower()
    if lower in _SKIP_PROVIDERS or lower.startswith("custom:"):
        return True
    if _normalize_provider(raw) in _SKIP_PROVIDERS:
        return True
    try:
        from hermes_cli.runtime_provider import has_named_custom_provider
        if has_named_custom_provider(raw):
            return True
    except (ImportError, AttributeError, OSError, TypeError, ValueError) as exc:
        logger.debug("custom provider lookup skipped for %s: %s", raw, exc)
    return False


def _base_url_owned_by_provider(provider: str, base_url: str, cfg: dict) -> bool:
    """True only when *base_url* is known to belong to *provider*."""
    from hermes_cli.route_identity import provider_owns_route
    return provider_owns_route(provider, base_url, cfg) is True


def _resolve_catalog_check_provider(key: str, cfg: Any) -> str:
    """Best-effort static provider for *key*'s catalog check.

    Returns ``""`` whenever the effective route cannot be determined statically
    (direct ``base_url`` endpoints, auxiliary ``auto`` fallback chains, empty or
    custom providers, or malformed config blocks).
    """
    if not isinstance(cfg, dict):
        return ""
    segs = key.strip().lower().split(".")
    if segs in (["model"], ["model", "default"]):
        model_cfg = cfg.get("model")
        if not isinstance(model_cfg, dict):
            return ""
        provider = str(model_cfg.get("provider") or "").strip()
        base_url = str(model_cfg.get("base_url") or "").strip()
        if not provider or _provider_skips_catalog_validation(provider):
            return ""
        if base_url and not _base_url_owned_by_provider(provider, base_url, cfg):
            return ""
        return provider

    if segs == ["delegation", "model"]:
        dele = cfg.get("delegation")
        if not isinstance(dele, dict):
            dele = {}
        dele_provider = str(dele.get("provider") or "").strip()
        dele_base_url = str(dele.get("base_url") or "").strip()
        if dele_base_url:
            # Per agent/subagents/config.py:560-567, delegation.base_url takes
            # precedence over parent inheritance when provider is unset/custom/auto,
            # and an unowned URL overrides the named provider's catalog.
            if dele_provider.lower() in ("", "custom", "auto"):
                return ""
            if _provider_skips_catalog_validation(dele_provider):
                return ""
            if not _base_url_owned_by_provider(dele_provider, dele_base_url, cfg):
                return ""
            return dele_provider
        if dele_provider:
            return "" if _provider_skips_catalog_validation(dele_provider) else dele_provider
        return _resolve_catalog_check_provider("model.default", cfg)

    if len(segs) == 3 and segs[0] == "auxiliary" and segs[2] == "model":
        aux_cfg = cfg.get("auxiliary")
        task_cfg = aux_cfg.get(segs[1]) if isinstance(aux_cfg, dict) else None
        if not isinstance(task_cfg, dict):
            return ""
        # In auxiliary.<task>, base_url overrides provider (config_route_guard.py:5)
        # and provider="auto" resolves via a runtime multi-level fallback chain.
        if str(task_cfg.get("base_url") or "").strip():
            return ""
        task_provider = str(task_cfg.get("provider") or "").strip()
        if not task_provider or task_provider.lower() == "auto":
            return ""
        if _provider_skips_catalog_validation(task_provider):
            return ""
        return task_provider

    return ""


def _slug_in_catalog(value: str, catalog: list[str], provider: str = "") -> bool:
    """Case-insensitive membership of *value* in *catalog*.

    Also accepts:
    - ``<canonical_provider>/<slug>`` when the prefix matches *provider*;
    - OpenRouter per-request routing variants (``:nitro`` / ``:floor`` / ...)
      via :func:`hermes_constants.openrouter_variant_base`, ONLY for OpenRouter.
    """
    ids = {str(m).strip().lower() for m in catalog}
    slug = value.strip()
    lower = slug.lower()
    if lower in ids:
        return True
    canonical = _normalize_provider(provider) if provider else ""
    if canonical and "/" in slug:
        prefix, rest = slug.split("/", 1)
        if prefix.strip().lower() == canonical and rest.strip().lower() in ids:
            return True
    if canonical == "openrouter":
        from hermes_constants import openrouter_variant_base
        base = openrouter_variant_base(slug)
        if base and base.strip().lower() in ids:
            return True
    return False


def _print_model_slug_warning(value: str, provider: str, catalog: list[str]) -> None:
    """Print the ``not in catalog`` warning plus up to three close matches."""
    matches: list[str] = []
    try:
        matches = get_close_matches(value, [str(m) for m in catalog], n=3, cutoff=0.6)
    except (TypeError, ValueError):
        matches = []
    print(
        color(f'⚠ "{value}" is not in provider "{provider}"\'s catalog.', Colors.YELLOW),
        file=sys.stderr,
    )
    if matches:
        print(
            color(f"  Did you mean: {', '.join(matches)}", Colors.YELLOW),
            file=sys.stderr,
        )


def _is_interactive() -> bool:
    """True only when BOTH stdin and stdout are TTYs."""
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def _warn_if_slug_not_in_catalog(value: str, provider: str) -> bool:
    """Check *value* against *provider*'s cached catalog and warn if absent.

    Returns ``True`` only when a non-empty catalog exists and *value* is missing
    from it. Fails open on skip providers, empty catalogs, and lookup errors.
    """
    try:
        if _provider_skips_catalog_validation(provider):
            return False
        canonical = _normalize_provider(provider)
        if not canonical or canonical in _SKIP_PROVIDERS:
            return False
        from hermes_cli.models import cached_provider_model_ids
        catalog = cached_provider_model_ids(canonical)
        if not catalog:
            return False
        if _slug_in_catalog(value, catalog, canonical):
            return False
        _print_model_slug_warning(value, canonical, catalog)
        return True
    except Exception:
        logger.debug("model catalog guard skipped for %s/%s", value, provider, exc_info=True)
        return False


def validate_model_slug_for_write(key: str, value: Any, *, force: bool) -> tuple[bool, str]:
    """Validate a model-routing leaf write BEFORE entering the config edit lock.

    Returns ``(aborted, provider)``. Never raises: config/catalog lookup errors
    fail open, while an interactive confirmation decline or EOF/interrupt aborts
    so an unconfirmed value is never written.
    """
    try:
        if _model_routing_provider_key(key) is None:
            return False, ""
        raw_value = str(value).strip() if value is not None else ""
        if not raw_value:
            return False, ""
        if key.strip().lower() == "model" and _looks_structured_value(raw_value):
            return False, ""
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
        provider = _resolve_catalog_check_provider(key, cfg)
        if not provider:
            return False, ""
        if not _warn_if_slug_not_in_catalog(raw_value, provider):
            return False, provider
    except Exception:
        logger.debug("model catalog validation skipped for %s", key, exc_info=True)
        return False, ""

    if force or not _is_interactive():
        return False, provider
    try:
        reply = input("  Set anyway? [y/N] ")
    except (EOFError, KeyboardInterrupt, OSError):
        return True, provider
    return reply.strip().lower() not in {"y", "yes"}, provider


def check_model_slug_before_write(key: str, value: Any, *, force: bool) -> None:
    """Abort with exit code 1 before acquiring the write lock when declined."""
    aborted, provider = validate_model_slug_for_write(key, value, force=force)
    if aborted:
        print(
            f"✗ Aborted: '{key}' was not set (model not in provider "
            f'"{provider}"\'s catalog).',
            file=sys.stderr,
        )
        sys.exit(1)


def warn_sibling_model_for_provider_write(key: str, value: Any, user_config: dict) -> None:
    """After setting a model-routing ``.provider`` key, warn (never block) if its
    already-configured sibling model slug is absent from the new provider's catalog.

    Called AFTER ``edit_for_config_set`` releases the write lock. Uses
    *user_config* (the post-write document) so any surviving ``base_url`` override
    still suppresses false-positive warnings.
    """
    try:
        sibling_model_key = _model_key_for_provider_path(key)
        if not sibling_model_key:
            return
        sibling_model_val = _config_node(user_config, sibling_model_key)
        if not isinstance(sibling_model_val, str) or not sibling_model_val.strip():
            return
        provider = _resolve_catalog_check_provider(sibling_model_key, user_config)
        if not provider and isinstance(value, str) and value.strip():
            return
        _warn_if_slug_not_in_catalog(sibling_model_val.strip(), provider)
    except Exception:
        logger.debug("sibling model validation skipped for %s", key, exc_info=True)
