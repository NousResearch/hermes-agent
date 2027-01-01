"""The retired ``compression.in_place`` key: compaction always runs in place.

A config that still says ``in_place: false`` (the rotating mode older releases offered) loads unchanged; the value
is ignored and one deprecation warning is logged per process, so existing ``config.yaml`` files never break.

Kept in its own module, re-exported by ``agent.compaction.policy``: a process updated in place may
already hold its pre-update ``policy`` in ``sys.modules``, without these names, so every caller imports
them from here, a module no older release had, which such a process loads fresh from disk.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

IN_PLACE_DEPRECATION_WARNING = (
    "compression.in_place: false is deprecated and ignored; compaction now always runs in-place. "
    "Remove compression.in_place from config.yaml to silence this warning."
)
_deprecation_warned = False


def in_place_compaction(cfg: dict[str, Any]) -> bool:
    """Always True: compaction keeps one session id. Logs the deprecation once when ``cfg`` (the ``compression``
    section) still carries a falsy ``in_place``."""
    global _deprecation_warned
    if "in_place" in cfg and not _deprecation_warned:
        # Call-time import: ``policy`` re-exports this module and stays stdlib-only; ``utils`` is not.
        from utils import is_truthy_value

        if not is_truthy_value(cfg.get("in_place"), default=True):
            _deprecation_warned = True
            logger.warning(IN_PLACE_DEPRECATION_WARNING)
    return True
