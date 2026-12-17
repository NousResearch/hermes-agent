"""Library modules behind the ``skill_manage`` tool (``tools/skill_manager_tool.py`` registers it).

Modules:
``staged_versions`` — what a staged skill write pins (the version of every target it touches) and
the approval-time check that those targets are unchanged.
"""

from tools.skill_manager.staged_versions import skill_base_versions, stale_skill_bases, staged_target_version

__all__ = ["skill_base_versions", "staged_target_version", "stale_skill_bases"]
