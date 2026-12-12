"""Locate a PM-packaged external tool binary (``bws``, ``iron-proxy``)."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def find_external_tool(name: str, *, install_if_missing: bool = False) -> Optional[Path]:
    """External tools do not require PM platform support; acquire only on a miss.

    Order: ``PATH``, then the PM-installed package, then (only with ``install_if_missing``)
    a lazy ``pm.ensure``. An install failure is logged and reads as not found."""
    if system := shutil.which(name):
        return Path(system)
    import pm

    selected = pm.installed_package(name)
    if selected is not None:
        return selected.binary
    if install_if_missing:
        try:
            pm.ensure(name)
            return pm.installed_package(name).binary
        except Exception as exc:  # health: allow BLE001 -- best-effort lazy install; any PM failure means "not found"
            logger.warning("%s auto-install failed: %s", name, exc)
    return None
