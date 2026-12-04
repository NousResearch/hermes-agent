"""Optional provider metadata joined to stock installed rows by on-disk skill path."""
from hermes_constants import get_hermes_home
from hermes_cli.skill_catalog.provenance import managed
from hermes_cli.skill_catalog.registry import snapshot
from hermes_cli.skill_catalog.service import pages
from hermes_cli.skill_catalog.validation import CatalogError


def extend_installed_rows(rows):
    from tools.skills_tool import _skill_catalog
    home = get_hermes_home()
    records = {}
    for entry in snapshot():
        try:
            records.update({r['target_relative_path']: (entry, r)
                            for r in pages(entry, 'installed', dict(limit=100))})
        except CatalogError:
            continue
    paths = {s['load_name']: s['path'].parent for s in _skill_catalog(skip_disabled=True)}
    for row in rows:
        directory = paths.get(row['name'])
        if directory is None or not directory.is_relative_to(home / 'skills'):
            continue
        marker = managed(directory)
        match = records.get(directory.relative_to(home / 'skills').as_posix())
        if marker is None:
            continue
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
