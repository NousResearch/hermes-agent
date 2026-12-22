"""Codex OAuth ``-900k`` large-context variant rules and suffix helpers.

Stdlib-only leaf module extracted from ``agent.model_metadata`` so static catalog
modules (``hermes_cli.codex_models``, ``hermes_cli.models_catalog_static``,
``hermes_cli.models``) do not pull in the full model metadata stack at CLI startup.
"""

from __future__ import annotations

import re
from typing import Any, Optional

# Codex OAuth's ``-900k`` picker variants opt a session into the account catalog's larger window. The
# account catalog decides: a slug whose row publishes ``max_context_window`` > ``context_window`` gets one,
# budget min(900K verified cap, catalog max) (#157241). The allowlist below is only the OFFLINE fallback
# (no catalog, or a row without both windows) so saved ``-900k`` picks still resolve; there only a stale-band
# advertisement (>= 272K, below the cap) is bumped. Live: 6-astra 920,043 OK / 1,000,043 rejected; 6.1-terra,
# 6.2-sol/astra 860,021 OK / ~1M rejected, catalog max 872K (2026-12-04); gpt-5.5 and 5.4-mini reject >272K.
CODEX_EXTENDED_CONTEXT_CAP = 900_000
_CODEX_OAUTH_STALE_ADVERTISED_FLOOR = 272_000  # lowest advertisement the offline bump may override
CODEX_CONTEXT_VARIANT_SUFFIX = "-900k"  # picker-only opt-in suffix; never sent on the wire
# Offline allowlist: exact routable slugs, no family prefixing (it would synthesize dead ``-pro`` variants);
# dated snapshots of the 5.6 / gpt-6 tier bases also qualify. gpt-daybreak-blue-latest is a verified Sol alias.
_CODEX_900K_SNAPSHOT_BASES = ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-6-sol", "gpt-6-luna")
_CODEX_900K_ELIGIBLE_BASES = frozenset({
    *_CODEX_900K_SNAPSHOT_BASES,
    "gpt-5.4",
    "gpt-daybreak-blue-latest",
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6.3-astra",
})
_CODEX_900K_SNAPSHOT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _bare_codex_slug(model: Optional[str]) -> str:
    """Lowercased slug without ``vendor/`` (display/auxiliary callers pass ``openai/gpt-5.6-sol-900k``)."""
    return (model or "").strip().lower().rsplit("/", 1)[-1]


def _allowlisted_900k_base(slug: str) -> bool:
    return slug in _CODEX_900K_ELIGIBLE_BASES or any(
        slug.startswith(base + "-") and _CODEX_900K_SNAPSHOT_RE.match(slug[len(base) + 1:])
        for base in _CODEX_900K_SNAPSHOT_BASES
    )


def codex_extended_window(slug: Optional[str], ctx: Any = None, max_ctx: Any = None) -> Optional[int]:
    """THE ``-900k`` rule (picker synthesis and context budget both use it): the extended window for
    ``slug`` given its catalog ``context_window``/``max_context_window``, or None when it has none.
    Both windows published: min(cap, max) when that exceeds ``ctx``, else None — the catalog is
    authoritative. Otherwise (offline, or a row missing/malforming either) only the allowlist qualifies."""
    if type(ctx) is int and type(max_ctx) is int and ctx > 0 and max_ctx > 0:
        window = min(CODEX_EXTENDED_CONTEXT_CAP, max_ctx)
        return window if window > ctx else None
    if not _allowlisted_900k_base(_bare_codex_slug(slug)):
        return None
    stale = type(ctx) is not int or _CODEX_OAUTH_STALE_ADVERTISED_FLOOR <= ctx < CODEX_EXTENDED_CONTEXT_CAP
    return CODEX_EXTENDED_CONTEXT_CAP if stale else None


def is_codex_900k_base(model: Optional[str]) -> bool:
    """Whether ``model`` is on the offline allowlist (the token-free answer: /model validation without a catalog,
    offline picker hints). Offering and budgets read the session's own catalog via :func:`codex_extended_window`."""
    slug = _bare_codex_slug(model)
    return bool(slug) and not slug.endswith(CODEX_CONTEXT_VARIANT_SUFFIX) and _allowlisted_900k_base(slug)


def _codex_variant_base(model: Optional[str]) -> Optional[str]:
    """Lowercased allowlisted base of a ``-900k`` variant, else None (``gpt-5.5-900k`` is an invalid alias)."""
    slug = _bare_codex_slug(model)
    base = slug[: -len(CODEX_CONTEXT_VARIANT_SUFFIX)] if slug.endswith(CODEX_CONTEXT_VARIANT_SUFFIX) else None
    return base if base is not None and is_codex_900k_base(base) else None


def is_codex_context_variant(model: Optional[str]) -> bool:
    """Suffix AND allowlisted base — ``gpt-5.5-900k`` is an invalid alias, not a variant."""
    return _codex_variant_base(model) is not None


def strip_codex_context_variant_suffix(model: Optional[str]) -> str:
    """The base model a ``-900k`` id means (vendor prefix kept) for everything but the context budget: the wire
    request, vision, pricing and Fast gates. Syntactic, never a catalog read: the suffix is Hermes' own alias
    namespace and Codex publishes no slug ending in it. Only the larger window needs catalog/allowlist evidence."""
    raw = (model or "").strip()
    return raw[: -len(CODEX_CONTEXT_VARIANT_SUFFIX)] if raw.lower().endswith(CODEX_CONTEXT_VARIANT_SUFFIX) else raw


has_codex_context_variant = is_codex_900k_base  # picker-side alias


def _verified_codex_ctx_for_slug(model_bare: str) -> Optional[int]:
    """Offline (allowlist) cap for a VALID ``-900k`` variant only; base slugs and ineligible aliases -> None."""
    base = _codex_variant_base(model_bare)
    return CODEX_EXTENDED_CONTEXT_CAP if base is not None and _allowlisted_900k_base(base) else None
