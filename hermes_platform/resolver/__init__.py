"""Resource resolution: where a tool or application is, and what state it is in."""

from contextlib import suppress

from hermes_platform.resolver.base import Effort, Inspection, Probe, Probeable, Resolver
from hermes_platform.resolver.core import (
    ABSENT,
    Candidate,
    CheckState,
    LookupContext,
    Observation,
    Resolution,
    locate_all_commands,
    locate_command,
)
from hermes_platform.resolver.git import (
    GitResolution,
    clear_git_usability_cache,
    inspect_git,
    is_git_command,
    is_usable_git_command,
    is_usable_git_executable,
    resolve_usable_git,
)

with suppress(ImportError):  # a partly updated install may lack it; everything else here must still import
    from hermes_platform.resolver.windows_system import system_tool

__all__ = [
    "ABSENT", "Candidate", "CheckState", "Effort", "GitResolution", "Inspection", "LookupContext",
    "Observation", "Probe", "Probeable", "Resolution", "Resolver",
    "clear_git_usability_cache", "inspect_git", "is_git_command", "is_usable_git_command",
    "is_usable_git_executable", "locate_all_commands", "locate_command", "resolve_usable_git", "system_tool",
]
