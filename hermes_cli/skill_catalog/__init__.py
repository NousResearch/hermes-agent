"""Experimental plugin-served catalogs.

``provider`` defines the synchronous plain-data contract. ``identity`` validates
immutable descriptors without running plugin attributes. Registry, service and
provenance modules own lifecycle, dispatch and skill-local write refusal.
"""

from hermes_cli.skill_catalog.provider import SkillCatalogProvider

__all__ = ["SkillCatalogProvider"]
