"""Content registrars on ``PluginContext``: plugin skills and Automation Blueprints.

Bound into the class body (``from hermes_cli.plugins_content import ...``), so they are ordinary
``ctx.register_*`` methods and get the same abandoned-load guard as every other registrar.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from hermes_cli.plugins_ledger import PluginRegistration
from hermes_cli.plugins_loader import _serialized_replacement

# Same logger as the rest of the ctx surface, so plugin-load diagnostics stay in one place.
logger = logging.getLogger("hermes_cli.plugins")

__all__ = ["register_automation_blueprint", "register_skill"]


def plugin_skill_owners(manager, qualified: str) -> set[str]:
    """The names ``plugins.enabled``/``plugins.disabled`` may use for the plugin that registered
    *qualified*: its key and manifest name. A portable plugin's skill prefix is a slug of its name
    (``foo.bar`` -> ``foo-bar``), so the prefix alone can name a different plugin."""
    entry = manager._plugin_skills.get(qualified) or {}
    owners = {v for v in (entry.get("plugin_key"), entry.get("plugin_name")) if isinstance(v, str) and v}
    return owners or {qualified.partition(":")[0]}


@_serialized_replacement
def register_skill(
    self, name: str, path: Path, description: str = "",
    frontmatter: Optional[Mapping[str, Any]] = None,
) -> PluginRegistration:
    """Register a read-only skill resolvable as ``'<plugin_name>:<name>'`` via ``skill_view()``,
    listed by ``skills_list`` and in the system prompt's ``<available_skills>`` while the plugin
    is enabled. ``frontmatter`` defaults to the file's own, so its ``platforms``/``environments``/
    ``requires_apps`` gates and ``metadata.hermes`` conditions apply; an empty ``description`` defaults to
    the frontmatter's. Not copied into ``~/.hermes/skills/``. Raises ``ValueError`` (``':'``/invalid
    chars) or ``FileNotFoundError``."""
    from agent.skill_utils import _NAMESPACE_RE, _SKILL_PROMPT_DESC_LIMIT_MAX, extract_skill_description, parse_frontmatter
    from hermes_cli.plugins_manifest import _portable_slug
    if ":" in name:
        raise ValueError(f"Skill name '{name}' must not contain ':' (the namespace is derived from the "
                         f"plugin name '{self.manifest.name}' automatically).")
    if not name or not _NAMESPACE_RE.match(name):
        raise ValueError(f"Invalid skill name '{name}'. Must match [a-zA-Z0-9_-]+.")
    # Plugin register() helpers commonly pass the SKILL.md location as str
    # (PluginManifest.path is stored as str); the registry and find_plugin_skill()
    # promise a Path downstream.
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SKILL.md not found at {path}")
    if frontmatter is None:  # the documented (name, path) form: the offer gates come from the file
        try:
            frontmatter, _ = parse_frontmatter(path.read_text(encoding="utf-8-sig", errors="replace"))
        except OSError:  # any existing path registers, a directory included
            frontmatter = {}
    if not str(description or "").strip():  # full length; the prompt clips it to the configured width
        description = extract_skill_description(dict(frontmatter or {}), limit=_SKILL_PROMPT_DESC_LIMIT_MAX)
    namespace = _portable_slug(self.manifest.name) if self.manifest.portable else self.manifest.name
    qualified = f"{namespace}:{name}"
    existing = self._manager._plugin_skills.get(qualified)
    # Native-over-native keeps last-wins replacement; a clash involving a portable plugin is refused
    # either way round, so one plugin's instructions never load under another's name.
    if existing and (self.manifest.portable
                     or (existing.get("portable") and existing.get("plugin_key") != self.plugin_id)):
        raise ValueError(f"Plugin skill '{qualified}' is already registered by plugin '{existing.get('plugin_key')}'")
    # The documented two-argument form — ctx.register_skill(name, skill_md) — is what the
    # developer guide shows and what the shipped plugins call, so a plugin that omits
    # `description`/`frontmatter` has no text of its own to register. Without this the
    # registry stored description="" / frontmatter={} and the skill surfaced in the
    # <available_skills> index with no routing signal at all. Read the SKILL.md's own
    # frontmatter once; explicit arguments still win.
    if not description or not frontmatter:
        try:
            from agent.skill_utils import parse_frontmatter
            parsed, _ = parse_frontmatter(path.read_text(encoding="utf-8-sig", errors="replace"))
        except Exception as exc:  # health: allow BLE001 -- a malformed SKILL.md must not abort plugin load; the skill still registers
            logger.warning("Plugin skill %s: could not read frontmatter from %s: %s",
                           name, path, exc, exc_info=True)
            parsed = {}
        if not frontmatter:
            frontmatter = dict(parsed)
        if not description:
            description = str(parsed.get("description") or "").strip()
    entry = {
        "path": path, "plugin": namespace, "plugin_key": self.plugin_id, "plugin_name": self.manifest.name,
        "portable": self.manifest.portable, "bare_name": name,
        "description": description, "frontmatter": dict(frontmatter or {}),
    }
    return self._register_entry("skill", qualified, self._manager._plugin_skills, entry,
                                "Plugin %s registered skill: %s", qualified, name)

def register_automation_blueprint(
    self, key: str, *, title: str, description: str, schedule_template: str,
    prompt_template: str, category: str = "general", slots: Iterable[Any] = (),
    deliver_default: str = "origin", skills: Iterable[str] = (), tags: Iterable[str] = (),
) -> Optional[PluginRegistration]:
    """Add an Automation Blueprint to this profile's catalog as ``'<plugin_name>:<key>'``
    (``/blueprint``, the dashboard/Desktop gallery). Fields mirror
    :class:`cron.blueprint_catalog.AutomationBlueprint`; ``slots`` are ``BlueprintSlot`` field
    mappings. Malformed input or a duplicate key logs a warning and returns ``None``."""
    from cron.blueprint_plugins import build_plugin_blueprint
    try:
        blueprint = build_plugin_blueprint(
            self.manifest.name, key, title=title, description=description,
            schedule_template=schedule_template, prompt_template=prompt_template, category=category,
            slots=slots, deliver_default=deliver_default, skills=skills, tags=tags,
        )
    except ValueError as exc:
        logger.warning("Plugin '%s' automation blueprint %r rejected: %s", self.manifest.name, key, exc)
        return None
    if blueprint.key in self._manager._automation_blueprints:
        logger.warning("Plugin '%s' automation blueprint %r is already registered",
                       self.manifest.name, blueprint.key)
        return None
    return self._register_entry("automation_blueprint", blueprint.key,
                                self._manager._automation_blueprints, blueprint,
                                "Plugin %s registered automation blueprint: %s", blueprint.key)
