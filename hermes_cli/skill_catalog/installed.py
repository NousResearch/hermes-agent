"""Optional provider metadata joined to stock installed rows by on-disk skill path."""
import functools
import logging
from pathlib import Path

from hermes_constants import get_hermes_home
from hermes_cli.skill_catalog.provenance import installed_plugins, managed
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


def extend_installed_rows(rows, discover=None):
    """``discover`` (the hub routes' scoped plugin lookup) runs once, only when some row is
    provider-managed, before provider data is read: a fresh process lists a consented provider's
    skills as installed instead of unavailable until a hub route happens to load it."""
    home = get_hermes_home()
    paths = {}
    if not all(row.get('path') for row in rows):
        from tools.skills_tool import _skill_catalog
        paths = {s['load_name']: s['path'].parent for s in _skill_catalog(skip_disabled=True)}
    plugins = functools.cache(installed_plugins)  # one manifest scan however many skills are marked
    marked = []
    for row in rows:
        directory = Path(row['path']) if row.get('path') else paths.get(row['name'])
        if directory is None or not directory.is_relative_to(home / 'skills'):
            continue
        marker = managed(directory, plugins)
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
