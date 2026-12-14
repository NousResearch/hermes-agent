"""Warm-pool slots: a hosted instance that boots with no owner and is handed one later, with no restart.

``HERMES_POOL_CLAIM_SECRET`` in the launch environment makes the instance a slot. ``POST /api/pool/claim``
reserves the slot once. Only ``.pool_claimed`` makes it an ordinary agent on restart.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from hermes_constants import get_process_hermes_home

POOL_CLAIM_SECRET_ENV = "HERMES_POOL_CLAIM_SECRET"


def claim_secret() -> Optional[str]:
    """The slot's launch secret; None on an ordinary instance, or when it is too short to trust."""
    secret = os.environ.get(POOL_CLAIM_SECRET_ENV, "").strip()
    return secret if len(secret) >= 32 else None


def claim_marker() -> Path:
    return get_process_hermes_home() / ".pool_claimed"


def claim_started() -> Path:
    return get_process_hermes_home() / ".pool_claim_started"


def is_pool_unclaimed() -> bool:
    return claim_secret() is not None and not claim_marker().exists()
