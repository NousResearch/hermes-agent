"""Skill-local provenance. Provider availability never gates unrelated local writes."""
import json
from pathlib import Path

from hermes_constants import get_hermes_home
from hermes_cli.plugins_discovery import (
    collect_directory_manifests, discover_entrypoint_manifests, resolve_manifest_winners)
from hermes_cli.plugins_manifest import manifest_key
from hermes_cli.skill_catalog.identity import source_id
from hermes_cli.skill_catalog.validation import CatalogError, _reference

MARKER = '.hermes-catalog.json'


def installed_plugins():
    directories = resolve_manifest_winners(collect_directory_manifests(get_hermes_home()))
    return {**{manifest_key(m): m for m in discover_entrypoint_manifests()}, **directories}


def managed(directory):
    marker = directory / MARKER
    if not marker.exists() and not marker.is_symlink():
        return None
    try:
        data = json.loads(marker.read_text(encoding='utf-8-sig'))
        if (type(data) is not dict or type(data.get('schema_version')) is not int
                or data['schema_version'] != 1 or type(data.get('plugin_id')) is not str
                or not data['plugin_id']):
            raise ValueError('Invalid marker')
        _reference(data.get('identifier'))
        source = data['identifier'].split(':')[0]
        if data.get('source') != source or source != source_id(data['plugin_id'], source.rsplit('.', 1)[-1]):
            raise ValueError('Invalid marker identity')
        if data.get('local_edits', 'allow') not in ('allow', 'refuse'):
            raise ValueError('Invalid local edit policy')
        return data if data['plugin_id'] in installed_plugins() else None
    except (OSError, ValueError, UnicodeError):
        return dict(message='Unreadable catalog marker. Repair this skill before editing.')


def refuse(*paths, name=None):
    root = get_hermes_home() / 'skills'
    targets = [Path(p).resolve() for p in paths]
    if not root.is_dir():
        return
    for marker in root.rglob(MARKER):
        directory = marker.parent
        if any(part.startswith('.') for part in directory.relative_to(root).parts):
            continue
        resolved = directory.resolve()
        overlaps = any(resolved == target or resolved in target.parents or target in resolved.parents
                       for target in targets)
        clash = bool(name and directory.name == Path(name).name)
        if (overlaps or clash) and (record := managed(directory)):
            if clash or record.get('message') or record.get('local_edits', 'allow') == 'refuse':
                raise CatalogError('ownership_conflict', record.get('message') or
                    'This skill refuses local writes under its provider policy. Use its catalog action.')


def lock_path():
    return get_hermes_home() / 'skills' / '.locks' / 'catalog.lock'
