"""Kanban limits. The concurrency module resolves dispatcher capacity by assignee."""

from .concurrency import DispatchLimits, normalize_profile_cap_overrides

__all__ = ["DispatchLimits", "normalize_profile_cap_overrides"]
