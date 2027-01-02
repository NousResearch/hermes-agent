"""Stub: the sqlite-v2 ``profile_identity`` repository, ``ProfileIdentityRepository``.

Every verb raises ``NotImplementedError`` until the implementation replaces this module and removes
``__stub__``; the store handle carries the attribute meanwhile, so the package's wiring is complete.
"""

from __future__ import annotations

from persistence.housekeeping.profile_identity import ProfileIdentityRepository

from .._backend import register_repository, stub_repository

__stub__ = True

register_repository("profile_identity", stub_repository("profile_identity", ProfileIdentityRepository))
