"""The ``api_content`` sidecar of a stored message row: the exact text the provider was sent for it.

Its own module so that the transcript store, and every command that imports it, reads a row without
loading the turn loop. Standard library only.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional


def extract_api_content_sidecar(msg: Mapping[str, Any]) -> Optional[str]:
    """Extract the ``api_content`` sidecar; ``None`` when absent/non-string."""
    v = msg.get("api_content")
    return v if isinstance(v, str) else None
