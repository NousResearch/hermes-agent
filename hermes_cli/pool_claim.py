"""Warm-pool slots: a hosted instance that boots with no owner and is handed one later, with no restart.

``HERMES_POOL_CLAIM_SECRET`` in the launch environment makes the instance a slot. ``POST /api/pool/claim``
reserves the slot once. Only ``.pool_claimed`` makes it an ordinary agent on restart.
"""
from __future__ import annotations

import os
from pathlib import Path

from hermes_constants import get_process_hermes_home

POOL_CLAIM_SECRET_ENV = "HERMES_POOL_CLAIM_SECRET"


def claim_marker() -> Path:
    return get_process_hermes_home() / ".pool_claimed"


def claim_started() -> Path:
    return get_process_hermes_home() / ".pool_claim_started"


def _unclaimed_secret() -> str | None:
    secret = os.environ.get(POOL_CLAIM_SECRET_ENV, "").strip()
    return secret if len(secret) >= 32 and not claim_marker().exists() else None


def is_pool_unclaimed() -> bool:
    return _unclaimed_secret() is not None


def available_claim_secret() -> str | None:
    # An interrupted claim is still unowned, but must never accept another owner.
    secret = _unclaimed_secret()
    return secret if secret and not claim_started().exists() else None
