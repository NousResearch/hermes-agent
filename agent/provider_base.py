"""Shared base classes for the pluggable-backend provider ABCs.

Every tool-provider ABC shares the same identity + ``hermes tools`` picker surface.
Concrete ABCs subclass :class:`ProviderBase` (or :class:`CatalogProviderBase` when
the backend also exposes a model catalog and is available by default) and add only
their domain methods. Plugins keep subclassing the concrete ABC, so ``isinstance``
checks and abstract-method sets are unchanged.
"""

from __future__ import annotations

import abc
from typing import Any, Dict, List, Optional

from hermes_sdk._spi_base import (
    CatalogProviderBase,
    ProviderBase,
)
