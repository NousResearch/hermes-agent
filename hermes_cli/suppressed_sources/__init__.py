"""Which ``hermes auth remove`` markers (``suppressed_sources`` in ``auth.json``) apply to a profile.

- ``across_profiles``: what a named profile honours when it reads through to the default profile's
  credentials, and which of the default profile's markers hold in every profile.
"""
from hermes_cli.suppressed_sources.across_profiles import (
    MACHINE_LOGIN_SOURCES,
    borrowable_rows,
    borrowable_store,
    in_force,
    may_borrow_state,
    without_removed,
)

__all__ = ["MACHINE_LOGIN_SOURCES", "borrowable_rows", "borrowable_store", "in_force", "may_borrow_state",
           "without_removed"]
