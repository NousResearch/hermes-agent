"""Which provider a bare-``custom`` ``model_aliases`` entry routes as under an explicit ``--provider custom``.

Split out of ``hermes_cli/model_switch.py`` (at its line cap); ``_route_explicit_provider`` calls it."""

from __future__ import annotations

from typing import Any

from hermes_cli.route_identity import normalize_route_base_url


def alias_endpoint_owner(st: Any, pdef: Any, alias: Any) -> str:
    """``st.target_provider`` (a ``model_switch._Switch``), or bare ``custom`` for a bare-endpoint
    alias at another endpoint than *pdef*'s.

    Bare ``custom`` takes its identity from ``model.base_url``, so ``/model <model> --provider custom``
    (what the CLI and TUI commit for an alias pick) resolves to the ``custom_providers`` entry owning
    that URL. An alias whose own provider is bare ``custom`` at another endpoint is not that entry's:
    kept under the entry's id, every turn re-resolves the entry's endpoint or key, not the alias's
    (#161848). It routes as bare ``custom`` at its endpoint, as when the alias name itself is typed.
    An alias that names the entry itself keeps the entry's id."""
    from hermes_cli.runtime_provider import _resolves_to_custom

    alias_url = normalize_route_base_url(getattr(alias, "base_url", ""))
    if not alias_url or not _resolves_to_custom(getattr(alias, "provider", "")):
        return st.target_provider
    return st.target_provider if alias_url == normalize_route_base_url(pdef.base_url) else "custom"
