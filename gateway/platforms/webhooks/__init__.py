"""Webhook adapter topic modules that outgrew ``gateway/platforms/webhook.py``.

``gateway/platforms/webhook.py`` stays the adapter (``platforms/<name>.py``, as the gateway guide
prescribes); its older flat ``webhook_*.py`` siblings stay until touched. New webhook topics live here:

- ``receipts``: the durable per-delivery receipt log (claims that dedupe a delivery across
  restarts, its outcome, and the history ``hermes webhook history`` reads).

Import the topic module directly; this package re-exports nothing.
"""

__all__: list[str] = []
