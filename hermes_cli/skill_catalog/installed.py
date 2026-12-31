"""Optional provider metadata joined to stock installed rows by on-disk skill path."""
import functools
import logging
from pathlib import Path

from hermes_constants import get_hermes_home
from hermes_cli.skill_catalog import provenance
from hermes_cli.skill_catalog.registry import snapshot
from hermes_cli.skill_catalog.service import pages
from hermes_cli.skill_catalog.validation import CatalogError

logger = logging.getLogger(__name__)


def _records():
    records = {}
    for entry in snapshot():
        try:
            records.update({r['target_relative_path']: (entry, r)
                            for r in pages(entry, 'installed', dict(limit=100))})
        except CatalogError:
            continue
    return records


def _marker_lookup():
    """``provenance.managed``, with one manifest scan however many skills are marked."""
    # A gateway updated in place still holds the provenance module it loaded at boot (the skill tools
    # import it), from before managed_among existed.
    among = getattr(provenance, 'managed_among', None)
    if among is None:
        return provenance.managed
    plugins = functools.cache(provenance.installed_plugins)
    return lambda directory: among(directory, plugins)


def extend_installed_rows(rows, discover=None):
    """``discover`` (the hub routes' scoped plugin lookup) runs once, only when some row is
    provider-managed, before provider data is read: a fresh process lists a consented provider's
    skills as installed instead of unavailable until a hub route happens to load it."""
    home = get_hermes_home()
    paths = {}
    if not all(row.get('path') for row in rows):
        from tools.skills_tool import _skill_catalog
        paths = {s['load_name']: s['path'].parent for s in _skill_catalog(skip_disabled=True)}
    managed = _marker_lookup()
    marked = []
    for row in rows:
        directory = Path(row['path']) if row.get('path') else paths.get(row['name'])
        if directory is None or not directory.is_relative_to(home / 'skills'):
            continue
        marker = managed(directory)
        if marker is not None:
            marked.append((row, directory, marker))
    if marked and discover is not None:
        try:
            discover()
        except Exception:  # health: allow BLE001 -- a failed load leaves rows unavailable
            logger.warning('Skill catalog discovery failed for the installed list', exc_info=True)
    records = _records()
    for row, directory, marker in marked:
        match = records.get(directory.relative_to(home / 'skills').as_posix())
        entry, record = match or (None, {})
        if entry and (marker.get('identifier') != record['identifier']
                      or marker.get('plugin_id') != entry.plugin_key
                      or marker.get('source') != entry.source_id):
            entry, record = None, {}
        name = row['name']
        row.update(record)
        row.update(name=name, provenance='provider', identifier=marker.get('identifier'),
            managed_state=record.get('managed_state', 'unavailable'),
            provider=dict(id=entry.descriptor.name if entry else marker.get('source'),
                          plugin_id=marker.get('plugin_id'),
                          label=entry.descriptor.label if entry else 'Managed plugin skill',
                          managed_state=record.get('managed_state', 'unavailable'),
                          actions=record.get('actions', [])))
    return rows


def hidden_skill_notes(catalog: list[dict]) -> list[str]:
    """One line per scanned copy the table leaves out: a different skill shadowed by a
    higher-precedence one (project > local > create_dir > external_dirs), or a same-tier
    duplicate even its exact path cannot load. Symlink views / identical copies stay silent."""
    from agent.skill_utils import provably_same_skill
    notes = []
    for s in catalog:
        if s["status"] == "ambiguous" and not s["load_name"]:
            clashing = [o for o in catalog if o["tier"] == s["tier"] and o["name"] == s["name"]]
            if len(clashing) > 1 and len({o["path"].resolve() for o in clashing}) == 1:
                notes.append(f"  {s['name']}: {s['path']} — the same file is reached through two skill folders; "
                             "it still loads")
                continue
            notes.append(f"  {s['name']}: {s['path']} — shares its name and path with another skill in "
                         "the same tier, so it cannot load; rename one")
        elif s["status"] == "shadowed":
            winners = s["shadowed_by"]
            if winners and not any(provably_same_skill([s["path"], w]) for w in winners):
                notes.append(f"  {s['name']}: {s['path']} — shadowed by {'; '.join(map(str, winners))}")
    return notes
