"""Scoped provider identity, published through the ordinary plugin load ledger."""
import threading
from dataclasses import dataclass
from pathlib import Path

from hermes_constants import hermes_home_key
from hermes_cli.config import load_config_readonly
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.plugin_capabilities import plugin_capability_granted
from hermes_cli.plugin_naming import NO_ALIASES
from hermes_cli.plugins_loader import _plugin_home_scope
from hermes_cli.plugins_discovery import alias_scope, gate_manifest
from hermes_cli.plugins_manifest import PluginManifest, manifest_key
from hermes_cli.skill_catalog.identity import Descriptor, describe, source_id
from hermes_cli.skill_catalog.provenance import installed_plugins

_lock = threading.RLock()
_entries: dict[str, dict[str, "Entry"]] = {}


@dataclass
class Entry:
    source_id: str
    plugin_key: str
    descriptor: Descriptor
    provider: object
    scope: str
    manifest: PluginManifest
    ready: bool = False

    def authorized(self):
        try:
            with _plugin_home_scope(Path(self.scope)):
                cfg = load_config_readonly()
                section = cfg.get('plugins') or {}
                enabled, disabled = section.get('enabled'), section.get('disabled') or []
                aliases = (alias_scope(installed_plugins().values(), disabled, enabled).of(self.plugin_key)
                           if self.manifest.aliases.names else NO_ALIASES)
                verdict = gate_manifest(self.manifest, set(disabled), set(enabled) if enabled is not None else None,
                                        aliases=aliases)
                plugin = (section.get('entries') or {}).get(self.plugin_key) or {}
                return (verdict.action in ('load', 'load_now') and plugin.get('enabled') is not False
                        and plugin_capability_granted(self.plugin_key, 'skills.catalog', config=cfg))
        except (OSError, ValueError, TypeError, AttributeError, ConfigBackendUnavailable):
            return False


def _descriptor(provider):
    from hermes_cli.plugin_host import is_hosted_object
    if is_hosted_object(provider):
        value = object.__getattribute__(provider, '__dict__').get('_skill_catalog_descriptor')
        if type(value) is not Descriptor:
            raise ValueError('Missing catalog descriptor.')
        return value
    return describe(provider)


def registration_key(ctx, provider):
    return source_id(manifest_key(ctx.manifest), _descriptor(provider).name)


def register_catalog(ctx, provider, *, scope=None):
    entry = Entry(registration_key(ctx, provider), manifest_key(ctx.manifest),
                  _descriptor(provider), provider, hermes_home_key(scope), ctx.manifest)
    if 'skills.catalog' not in ctx.manifest.capabilities or not entry.authorized():
        raise ValueError('Catalog capability must be declared and granted.')
    with _lock:
        rows = _entries.setdefault(entry.scope, {})
        if entry.source_id in rows:
            raise ValueError('Catalog already registered.')
        rows[entry.source_id] = entry
    return True


def snapshot_registration(name, *, scope=None):
    with _lock:
        entry = _entries.get(hermes_home_key(scope), {}).get(name)
        return entry.provider if entry else None


def restore_registration(name, current, previous, *, scope=None):
    with _lock:
        rows = _entries.get(hermes_home_key(scope), {})
        entry = rows.get(name)
        if entry is None or entry.provider is not current:
            return False
        rows.pop(name)
    return True


def snapshot(*, scope=None):
    with _lock:
        return tuple(row for row in _entries.get(hermes_home_key(scope), {}).values() if row.ready)


def publish(key, *, scope=None):
    with _lock:
        _entries[hermes_home_key(scope)][key].ready = True


def admission_error(manifest):
    return '' if 'skills.catalog' in manifest.capabilities else 'Catalog capability is not declared.'
