"""Static site folder publish host: opt-in, public links only (see ``host.py``)."""

from __future__ import annotations

from .host import StaticSiteHost


def register(ctx) -> None:
    if not hasattr(ctx, "register_publish_host"):
        return
    try:
        ctx.register_publish_host(StaticSiteHost(lambda key: ctx.get_config(key)))
    except Exception:  # health: allow BLE001 -- an older or host-isolated core without the seam
        import logging

        logging.getLogger(__name__).warning("static-site: this Hermes cannot register publish hosts")
