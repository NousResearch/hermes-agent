"""Picker-only search aliases for model ids."""

from __future__ import annotations

# Lowercased wire id → extra tokens appended to the search haystack only.
_MODEL_SEARCH_ALIASES: dict[str, tuple[str, ...]] = {
    "k3": ("kimi-k3", "kimi"),
    # OpenCode Zen serves the "Ox Alpha" stealth model under an opaque
    # preview slug; let users find it by its public codename.
    "x-preview-f-free": ("ox-alpha", "ox")}

# Explicit dedup canonical overrides, kept separate from search-only aliases:
# ``_MODEL_SEARCH_ALIASES`` tokens (such as ``kimi-k3`` alongside ``k3``) are for search
# matching only — on the Kimi Coding Plan ``k3`` is the actual wire ID while ``kimi-k3``
# is an open-platform slug, so folding ``k3`` into ``kimi-k3`` drops a real Coding Plan model.
_MODEL_ALIAS_CANONICAL: dict[str, str] = {}


def model_alias_canonical(model: str) -> str:
    """Return the dedup canonical id for a model (search-only aliases pass through unchanged)."""
    key = (model or "").strip().lower()
    return _MODEL_ALIAS_CANONICAL.get(key, key)


def model_search_text(model: str) -> str:
    """Haystack for fuzzy/substring model search; never changes the wire id sent to the provider."""
    mid = (model or "").strip()
    if not mid:
        return model or ""
    aliases = _MODEL_SEARCH_ALIASES.get(mid.lower())
    return f"{mid} {' '.join(aliases)}" if aliases else mid
