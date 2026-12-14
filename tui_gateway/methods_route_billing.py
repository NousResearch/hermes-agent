"""``billing.route_policies``: the `hermes usage --routes` preview for the Desktop Billing page.

Which account pays for the primary, the delegation worker and each fallback, and per route what
enforces a plan limit, whether usage past it can be billed, whether a cap is known, what a reset
does and where only the vendor can change it. Built by ``agent.route_billing`` from stored settings
only (no request sent, nothing written), in the focused profile's scope.
Bodies are rebound onto server.py's globals (method_ctx.bind_module) and reference them bare.
"""

import logging

from .method_ctx import HandlerRegistry, bind_module

logger = logging.getLogger(__name__)
_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


def route_policies_document(config: dict) -> dict:
    from agent.route_acceptance import acceptance_required, accepted_payers, row_accepted
    from agent.models_dev import catalogs_cache_only
    from agent.route_billing import (
        build_route_preview, paid_crossing, preview_fingerprint, profile_nous_payer, route_policy, row_payer_key,
    )

    rows = build_route_preview(config)
    with catalogs_cache_only():
        own_nous = profile_nous_payer(config)
    accepted = accepted_payers()
    crossing = paid_crossing(rows)
    return {
        "ok": True, "fingerprint": preview_fingerprint(rows), "acceptance_required": acceptance_required(config),
        "paid_crossing": crossing.role if crossing else None,
        "routes": [row.document() | route_policy(row) | {
            "accepted": row_accepted(row, accepted),
            # billing.state (Keep going on credits, monthly cap) describes this profile's Nous login only.
            "profile_nous_account": bool(own_nous) and row.provider == "nous" and row_payer_key(row) == own_nous,
        } for row in rows],
    }


@method("billing.route_policies")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Fail-open like the other billing reads: a config the preview cannot read answers ``ok`` false."""
    try:
        from hermes_cli.config import load_config_readonly
        return _ok(rid, route_policies_document(load_config_readonly()))  # ty: ignore[unresolved-reference]
    except Exception:  # health: allow BLE001 -- fail-open billing read; the page shows nothing for routes
        logger.warning("billing.route_policies failed", exc_info=True)
        return _ok(rid, {"ok": False, "error": "could not read the configured routes"})  # ty: ignore[unresolved-reference]


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
