"""Baseline check of a profile that a restricted access group runs in (``gateway.access_groups``).

A restricted group's messages run only in a profile whose configuration passes these rules: the
platform's toolset list is exact and names neither ``cronjob`` nor ``kanban``, ``@`` references
are off, media delivery trusts only the profile's own caches (or none) under strict delivery, the
platform's required values hold (``PlatformEntry.restricted_profile_values``), the working
directory lies inside the profile, a memory provider has valid fields for every restricted group
using the profile, and approvals are not opened to other approvers. A finding names the rule, the
configuration path and the reason, never a value.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence


@dataclass(frozen=True)
class CheckResult:
    """``ok`` False: the profile fails; ``findings`` say why, one line each. ``waivable`` False: the
    check could not judge the profile at all, and ``enforce_checks: false`` must not turn the failure
    into a warning."""

    ok: bool
    findings: tuple[str, ...] = ()
    waivable: bool = True


# Until the check exists, no restricted group runs, whatever enforce_checks says.
_NOT_AVAILABLE = CheckResult(ok=False, findings=("check: the baseline check is not available",), waivable=False)


def check_restricted_profile(home: Path, *, platform: str, groups: Sequence[Any],
                             receiving_bot_profile: Optional[bool] = None) -> CheckResult:
    """Check the profile at *home* for the restricted *groups* of *platform* being judged: resolving
    a message passes the one group that matched, ``/policy check`` may pass several. Only these
    groups' fields take part in the memory-provider rule, and its findings name the group.
    *receiving_bot_profile*: whether *home* is the profile owning the bot that receives the
    group's messages (``None``: not known). Never raises: a profile whose configuration cannot be
    read fails."""
    return _NOT_AVAILABLE
