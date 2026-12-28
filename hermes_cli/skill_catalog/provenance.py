"""Skill-local provenance. Provider availability never gates unrelated local writes."""
import json
from pathlib import Path

from agent.skill_utils import iter_skill_index_files
from hermes_constants import get_hermes_home
from hermes_cli.plugins_discovery import (
    collect_directory_manifests, discover_entrypoint_manifests, resolve_manifest_winners)
from hermes_cli.plugins_manifest import manifest_key
from hermes_cli.skill_catalog.identity import source_id
from hermes_cli.skill_catalog.validation import CatalogError, _reference

MARKER = '.hermes-catalog.json'


def _is_catalog_marker(rel_path):
    """Whether any part of ``rel_path`` is the marker name as it lands on disk. The hub strip and every agent
    writer share this one predicate: ``_normalize_bundle_path`` trims the path and drops ``.`` parts, and
    Windows/macOS fold case (Windows also trailing dots and spaces), so each part is judged trimmed and
    case-folded. Every part is judged, not only the last: ``.hermes-catalog.json/x.md`` lands the marker's
    name as a folder. Only a provider's install path writes the marker."""
    parts = [part for part in str(rel_path).strip().replace('\\', '/').split('/') if part not in ('', '.')]
    return any(part.rstrip(' .').casefold() == MARKER for part in parts)


def installed_plugins():
    directories = resolve_manifest_winners(collect_directory_manifests(get_hermes_home()))
    return {**{manifest_key(m): m for m in discover_entrypoint_manifests()}, **directories}


def _marker_file(directory):
    """The marker path when it can be a marker: at a skill root (a ``SKILL.md`` beside it, which a provider
    publishes together with the marker) and a regular file, or a symlink (followed by ``read_text``; dangling
    or pointing at a directory, it stays an unreadable marker). Anywhere else the name is an ordinary path:
    a directory of that name names no owner, and a file below a skill root (a reference, a plugin tree kept
    under ``templates/`` with main's own ``.hermes-catalog.json`` sidecar) or at the skills root claims
    nothing, so its skill is an ordinary local skill."""
    marker = directory / MARKER
    # Asked first: almost no skill has one, and ``refuse`` asks for every installed skill on each write.
    if not (marker.is_file() or marker.is_symlink()) or not (directory / 'SKILL.md').is_file():
        return None
    # A skill root is a folder with a SKILL.md that is neither the skills root nor inside another skill: a
    # folder holding a SKILL.md below a skill (a plugin tree with its own root SKILL.md kept under
    # ``templates/``, a managed skill copied in) is that skill's content, never a claim on it.
    root = get_hermes_home() / 'skills'
    if directory == root or any((parent / 'SKILL.md').is_file() for parent in directory.parents
                                if parent != root and parent.is_relative_to(root)):
        return None
    return marker


def managed(directory):
    """The marker of the provider-managed skill at ``directory``, else None."""
    return managed_among(directory, installed_plugins)


def managed_among(directory, plugins):
    """:func:`managed` with ``plugins()`` standing in for :func:`installed_plugins`, so a caller can check
    many skills against one scan of them."""
    marker = _marker_file(directory)
    if marker is None:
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
        # Only a plugin whose manifest declares the capability can own a skill. Installed is enough
        # (disabled or offline providers keep their skills managed as unavailable); any other installed
        # plugin named by a marker, bundled ones included, leaves the folder an ordinary local skill.
        owner = plugins().get(data['plugin_id'])
        return data if owner is not None and 'skills.catalog' in owner.capabilities else None
    except (OSError, ValueError, UnicodeError):
        return dict(message='Unreadable catalog marker. Repair this skill before editing.')


def refuse(*paths, name=None):
    root = get_hermes_home() / 'skills'
    targets = [Path(p).resolve() for p in paths]
    if not root.is_dir():
        return
    # Use the same cycle-safe walk as skill lookup, including linked skill directories.
    for skill_md in iter_skill_index_files(root, "SKILL.md"):
        directory = skill_md.parent
        if _marker_file(directory) is None:  # only a marker FILE at a skill root is a marker
            continue
        if any(part.startswith('.') for part in directory.relative_to(root).parts):
            continue
        resolved = directory.resolve()
        overlaps = any(resolved == target or resolved in target.parents or target in resolved.parents
                       for target in targets)
        clash = bool(name and directory.name == Path(name).name)
        if (overlaps or clash) and (record := managed(directory)):
            if record.get('message'):  # unreadable: it cannot name an owner, so it guards only its own folder
                if overlaps:
                    raise CatalogError('ownership_conflict', record['message'])
            elif clash or record.get('local_edits', 'allow') == 'refuse':
                raise CatalogError('ownership_conflict',
                    'This skill refuses local writes under its provider policy. Use its catalog action.')


def lock_path():
    return get_hermes_home() / 'skills' / '.locks' / 'catalog.lock'
