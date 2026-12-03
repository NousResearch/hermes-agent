"""Delisted model ids that a provider still LISTS but no longer serves.

A provider's ``/models`` listing can advertise ids its inference endpoint rejects. The picker
merges that live listing with a curated floor, so without a filter the picker offers slugs that
fail on first use. Each set below is filtered out of the FINAL rows, so no path can offer one.

Two known cases:

* ``-free`` slugs the OpenCode relay still LISTS but no longer serves: the Go-only twin
  (``ox-alpha-free``) and the promo it delisted without removing from ``/models``
  (``deepseek-v4-flash-free``). The live-first keyed Zen/Go pickers filter through this so a
  stale live listing can never route into a 400/403 (#111749).
* MiniMax keeps retired ids in its catalog listing, but its inference endpoint rejects them
  with ``not_found_error`` / "The model ... is no longer available" (2069) -- offering one in the
  picker sends the user straight into a 404.
"""

from __future__ import annotations

from typing import Optional

# ``-free`` slugs the relay still LISTS but no longer serves.
_OPENCODE_FREE_EXCLUDED_MODELS = frozenset(
    {"ox-alpha-free", "deepseek-v4-flash-free", "x-preview-f-free"}
)

# MiniMax ids whose inference endpoint answers "no longer available" (2069).
_MINIMAX_RETIRED_MODELS = frozenset(
    {"minimax-m2", "minimax-m2.1", "minimax-m2.1-highspeed"}
)

# Providers whose live listing is authoritative enough to filter against a fixed delisted set.
# OpenCode Zen/Go lead the live listing; MiniMax's curated floor and live listing agree on the
# retired ids, so both are filtered.
_DELISTED_BY_PROVIDER: dict[str, frozenset[str]] = {
    "minimax": _MINIMAX_RETIRED_MODELS,
    "minimax-cn": _MINIMAX_RETIRED_MODELS,
    "minimax-oauth": _MINIMAX_RETIRED_MODELS,
}


def drop_delisted_models(
    normalized: str,
    rows: Optional[list[str]],
    live_first_providers: frozenset[str],
) -> Optional[list[str]]:
    """Drop ids the provider still lists but no longer serves from *rows*.

    ``live_first_providers`` are the pickers whose live API is authoritative (OpenCode Zen/Go),
    so their delisted set always applies. MiniMax is filtered too: its live listing keeps
    advertising retired ids that its own inference endpoint rejects with 2069.
    """
    if not rows:
        return rows
    excluded = _OPENCODE_FREE_EXCLUDED_MODELS if normalized in live_first_providers else None
    if excluded is None:
        excluded = _DELISTED_BY_PROVIDER.get(normalized)
    if excluded is None:
        return rows
    return type(rows)(m for m in rows if str(m).lower() not in excluded)
