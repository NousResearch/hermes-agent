"""Structured preflight refusals shared by all checks."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Problem:
    """One actionable refusal; paths are absolute and flags override only the named check."""

    code: str
    message: str
    paths: tuple[str, ...]
    overridable_by: str | None = None
