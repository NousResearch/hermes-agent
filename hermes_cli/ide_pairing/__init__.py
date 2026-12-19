"""Opt-in pairing of a running classic CLI session with one editor window.

- ``store``: the pairing records under ``<HERMES_HOME>/ide_pairing/`` (offer, confirm, send, take,
  revoke) that the CLI and ACP processes share.
- ``terminal``: the classic CLI's ``/ide`` toggle and the per-turn pickup of editor context.
"""
from hermes_cli.ide_pairing.store import (
    OFFER_TTL_SECONDS,
    Pairing,
    PairingRefused,
    confirm,
    offer,
    offers_for,
    paired_with,
    revoke,
    send,
    status,
    take_context,
)

__all__ = [
    "OFFER_TTL_SECONDS",
    "Pairing",
    "PairingRefused",
    "confirm",
    "offer",
    "offers_for",
    "paired_with",
    "revoke",
    "send",
    "status",
    "take_context",
]
